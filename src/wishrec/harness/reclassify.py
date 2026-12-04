"""Reclassify pre-fix context-overflow units of a run directory as context-cap results.

Before the context cap existed, a generator call rejected with vLLM's "maximum context
length" 400 set the unit's ``api_error``: the loop stopped at the overflow, the workspace
was evaluated, and then the unit was treated as missing everywhere (``results.jsonl``,
the summaries, the aggregate report) and re-run on resume, where the seeded conversation
overflowed identically.  The loop now treats the overflow as a budget cap like the turn
cap (see :mod:`wishrec.harness.loop`), so such a unit already holds exactly the result
the current code would record.

``python -m wishrec.harness.reclassify RUN_DIR [--dry-run]`` rewrites each such unit under
``RUN_DIR/units`` in place:

* ``api_error`` becomes ``""`` and ``context_cap_hit`` becomes ``true``;
* a ``context_cap_hit`` trace event is appended (marked ``"reclassified": true``);
* a ``reclassified`` block records the original error, the reason and the time.

Nothing else changes: pass, bucket, evaluation, final solution and ``config_hash`` are
kept, so the unit still belongs to the run's configuration.  Only generator-loop errors
are eligible (the unit's ``api_error`` trace event must carry the same message); H3
self-check failures, direct-sample errors and every non-overflow error are left alone.

Afterwards ``results.jsonl`` is rebuilt with the runner's own record selection and writer,
using the ``config`` and ``config_hash`` stored in ``manifest.json`` (recomputing them
would pick up the new ``harness_source_hash`` and orphan every unit).  The manifest drops
the reclassified entries from ``errors``, decrements the affected shards' ``errors``
counts, refreshes ``units_completed``/``status`` and lists the units under
``reclassified_units``.  The aggregate ``summary.json``/``report.md`` are not touched;
rerun ``python -m wishrec.harness.report RUN_DIR`` to refresh them.

The tool is idempotent: a rewritten unit no longer has an ``api_error``, and a unit
already listed in the manifest is not counted again.  Every non-dry run rebuilds
``results.jsonl`` and reconciles the manifest but writes only files whose content changes,
so a second invocation on a consistent run writes nothing; it exits 1 if a reclassified
unit is absent from the rebuilt results.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from .config import atomic_write_json, atomic_write_text, utc_now_iso
from .llm import is_context_overflow
from .runner import _stored_unit_records, write_results_jsonl

REASON = (
    "context overflow is a budget cap; the unit already ended at the overflow and its "
    "workspace was evaluated"
)
#: Same truncation the loop applies to the ``context_cap_hit`` trace event's error.
TRACE_ERROR_CHARS = 1000


def _sample(unit: dict) -> int:
    return int(unit.get("sample_index", 0) or 0)


def _unit_name(unit: dict) -> str:
    """Return the runner's ``condition/sample/task`` unit key for a stored unit record."""
    return f"{unit.get('condition')}/{_sample(unit)}/{unit.get('task_key')}"


def _error_prefix(unit: dict) -> str:
    """Return the ``condition/task/sample: `` prefix the runner gives a manifest error."""
    return f"{unit.get('condition')}/{unit.get('task_key')}/{_sample(unit)}: "


def is_legacy_context_overflow(unit: dict) -> bool:
    """Return True for a completed loop unit whose generator call overflowed the context.

    The generator path of the pre-fix loop recorded the same message as ``api_error`` and
    as an ``api_error`` trace event; requiring both keeps H3 self-check errors (prefixed
    ``self_check``, logged as ``self_check_error``) and direct-sample errors out.
    """
    error = unit.get("api_error") or ""
    if unit.get("status") != "complete" or not error or not is_context_overflow(error):
        return False
    return any(
        event.get("event") == "api_error" and event.get("error") == error
        for event in unit.get("trace_events") or []
    )


def reclassify_unit(unit: dict, *, at: str) -> dict:
    """Return a copy of a legacy overflow unit rewritten as a context-cap result."""
    original = str(unit["api_error"])
    rewritten = dict(unit)
    rewritten["api_error"] = ""
    rewritten["context_cap_hit"] = True
    rewritten["trace_events"] = [
        *(unit.get("trace_events") or []),
        {
            "event": "context_cap_hit",
            "turns": unit.get("turns", 0),
            "error": original[:TRACE_ERROR_CHARS],
            "reclassified": True,
        },
    ]
    rewritten["reclassified"] = {
        "from": "api_error",
        "api_error": original,
        "reason": REASON,
        "at": at,
    }
    return rewritten


def _in_configuration(unit: dict, config: dict, digest: str) -> bool:
    """Return True if ``unit`` belongs to the manifest's configuration.

    Mirrors the runner's record selection (config hash, conditions, task keys, sample
    indices) so a unit left behind by a forced partial rerun is never rewritten or
    recorded: it is not part of ``results.jsonl`` either.
    """
    if unit.get("config_hash") != digest:
        return False
    if unit.get("condition") not in (config.get("conditions") or []):
        return False
    tasks = config.get("task_keys") or []
    if tasks and unit.get("task_key") not in tasks:
        return False
    samples = config.get("sample_indices") or []
    return not samples or unit.get("sample_index", 0) in samples


def _shard_index(config: dict, unit: dict, count: int) -> int | None:
    """Return the shard (of ``count``) that planned ``unit``, in the runner's order.

    The runner plans condition x task x sample and gives shard ``i`` every unit whose
    planned index is ``i`` modulo the shard count.
    """
    conditions = list(config.get("conditions") or [])
    tasks = list(config.get("task_keys") or [])
    samples = list(config.get("sample_indices") or [0])
    try:
        index = (
            conditions.index(unit.get("condition")) * len(tasks) * len(samples)
            + tasks.index(unit.get("task_key")) * len(samples)
            + samples.index(_sample(unit))
        )
    except ValueError:
        return None
    return index % max(1, count)


def _update_manifest(manifest: dict, new_units: list[dict], stored: int) -> dict:
    """Return the manifest with ``new_units`` removed from its error records."""
    manifest = dict(manifest)
    config = manifest.get("config") or {}
    if isinstance(manifest.get("errors"), list):
        prefixes = {_error_prefix(unit) for unit in new_units}
        manifest["errors"] = [
            entry
            for entry in manifest["errors"]
            if not (
                isinstance(entry, str)
                and any(entry.startswith(prefix) for prefix in prefixes)
                and is_context_overflow(entry)
            )
        ]
    shards = []
    for entry in manifest.get("shards") or []:
        if isinstance(entry, dict) and isinstance(entry.get("errors"), int):
            count = int(entry.get("count", 1) or 1)
            hits = sum(
                1 for unit in new_units if _shard_index(config, unit, count) == entry.get("index")
            )
            shards.append({**entry, "errors": max(0, entry["errors"] - hits)})
        else:
            shards.append(entry)
    if "shards" in manifest:
        manifest["shards"] = shards
    if "units_completed" in manifest:
        manifest["units_completed"] = stored
    planned = manifest.get("units_planned", manifest.get("planned_units"))
    if manifest.get("status") in ("complete", "partial") and isinstance(planned, int):
        manifest["status"] = "complete" if stored >= planned else "partial"
    if new_units or "reclassified_units" in manifest:
        manifest["reclassified_units"] = [
            *(manifest.get("reclassified_units") or []),
            *(
                {
                    "unit": _unit_name(unit),
                    "path": unit["_path"],
                    "api_error": unit["reclassified"]["api_error"],
                    "at": unit["reclassified"]["at"],
                }
                for unit in new_units
            ),
        ]
    return manifest


def _results_text(records: list[dict]) -> str:
    """Return the exact ``results.jsonl`` text the runner's writer produces for ``records``."""
    with tempfile.TemporaryDirectory() as scratch:
        write_results_jsonl(Path(scratch), records)
        return (Path(scratch) / "results.jsonl").read_text(encoding="utf-8")


def reclassify_run(run_dir: Path, *, dry_run: bool = False) -> dict:
    """Reclassify the legacy context-overflow units of ``run_dir``; return what changed.

    Returns ``{"reclassified": [unit keys rewritten (or, with dry_run, to rewrite)],
    "recorded": [unit keys newly listed in the manifest], "results_rows": int | None,
    "missing": [reclassified unit keys absent from the rebuilt results]}``.

    Every non-dry call rebuilds ``results.jsonl`` and reconciles the manifest, but writes
    a file only if its content would change, so a call on a consistent run writes nothing.
    """
    run_dir = Path(run_dir)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = manifest["config"]
    digest = manifest["config_hash"]
    at = utc_now_iso()

    rewrites: list[tuple[Path, dict]] = []
    reclassified_on_disk: list[dict] = []
    for path in sorted((run_dir / "units").rglob("*.json")):
        try:
            unit = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(unit, dict) or not _in_configuration(unit, config, digest):
            continue
        if is_legacy_context_overflow(unit):
            unit = reclassify_unit(unit, at=at)
            rewrites.append((path, unit))
        if isinstance(unit.get("reclassified"), dict):
            reclassified_on_disk.append({**unit, "_path": path.relative_to(run_dir).as_posix()})

    # Units rewritten earlier but not yet in the manifest (an interrupted earlier call)
    # are recorded now, so a rerun completes the job instead of skipping it.
    recorded = {entry.get("unit") for entry in manifest.get("reclassified_units") or []}
    new_units = [unit for unit in reclassified_on_disk if _unit_name(unit) not in recorded]
    result: dict = {
        "reclassified": [_unit_name(unit) for _, unit in rewrites],
        "recorded": [_unit_name(unit) for unit in new_units],
        "results_rows": None,
        "missing": [],
    }
    if dry_run:
        return result

    for path, unit in rewrites:
        atomic_write_json(path, unit)
    records = _stored_unit_records(run_dir, config, digest)
    results_path = run_dir / "results.jsonl"
    text = _results_text(records)
    if not results_path.is_file() or results_path.read_text(encoding="utf-8") != text:
        atomic_write_text(results_path, text)
    updated = _update_manifest(manifest, new_units, len(records))
    if updated != manifest:
        atomic_write_json(manifest_path, updated)
    result["results_rows"] = len(records)
    # A converted unit the rebuild could not read back would silently vanish from the
    # results; surface it so the caller can fail loudly and a rerun can repair it.
    stored = {_unit_name(unit) for unit in records}
    result["missing"] = [
        _unit_name(unit) for unit in reclassified_on_disk if _unit_name(unit) not in stored
    ]
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI entry: reclassify one run directory and print a short summary."""
    parser = argparse.ArgumentParser(
        prog="python -m wishrec.harness.reclassify",
        description="Rewrite pre-fix context-overflow api_error units as context-cap results.",
    )
    parser.add_argument("run_dir", type=Path, help="run directory with manifest.json and units/")
    parser.add_argument(
        "--dry-run", action="store_true", help="list the units that would change; write nothing"
    )
    args = parser.parse_args(argv)
    run_dir: Path = args.run_dir
    if not (run_dir / "manifest.json").is_file():
        print(f"error: {run_dir / 'manifest.json'} not found", file=sys.stderr)
        return 2

    result = reclassify_run(run_dir, dry_run=args.dry_run)
    units = result["reclassified"]
    if args.dry_run:
        print(f"dry run: {len(units)} unit(s) would be reclassified as context caps")
    else:
        print(f"reclassified {len(units)} unit(s) as context caps")
    for name in units:
        print(f"  {name}")
    if result["missing"]:
        print(
            "error: reclassified unit(s) missing from the rebuilt results.jsonl "
            "(unreadable?); rerun after fixing: " + ", ".join(result["missing"]),
            file=sys.stderr,
        )
        return 1
    if result["results_rows"] is not None:
        print(
            f"rebuilt {run_dir / 'results.jsonl'} ({result['results_rows']} rows) and updated "
            f"{run_dir / 'manifest.json'}; rerun `python -m wishrec.harness.report {run_dir}` "
            "to refresh summary.json and report.md"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())


__all__ = [
    "REASON",
    "is_legacy_context_overflow",
    "main",
    "reclassify_run",
    "reclassify_unit",
]
