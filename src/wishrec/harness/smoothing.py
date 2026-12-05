"""L3 smoothing: rewrite the train and pilot wishes with the generator endpoint.

The mechanical L3 is the whole parsed intent prose.  The milestone smooths it into a natural
wish with a language model before the pilot.  This module executes that step against the
operator's Qwen3-8B endpoint:

    python -m wishrec.harness.smoothing --run-id r2b-pilot --splits train pilot

``--levels results/levels-v2`` smooths the v2 records instead of the v1 default; the
manifest then records that artifact's paths and SHA-256s.  It writes
``results/runs/<run-id>/smoothing/wishes.jsonl`` (one record per task) plus a manifest, and
is resumable: completed task keys are skipped on a second invocation, and each new record is
appended immediately so an interrupted Colab session keeps its progress.  The
500 ``train`` tasks feed the detector refit; the 100 ``pilot`` tasks are the ones the harness
runs, so both use one smoothed-wish artifact.  The 300 ``heldout`` tasks are refused by
default.

The preregistered final evaluation smooths the held-out wishes once, with the same prompt
and sampling, into its own run directory:

    python -m wishrec.harness.smoothing --run-id r4-heldout --levels results/levels-v2 \
        --splits heldout --confirm-heldout --preregistration docs/preregistration-heldout.md

``--splits heldout`` must then be the only split, and the preregistration must name the run
id and the levels SHA-256 (:func:`wishrec.harness.heldout.check_preregistration`).  The
manifest records the preregistration, and ``runner final`` refuses held-out wishes smoothed
under any other.  The detector is not refit on them.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ..smoothing import (
    ARTIFACT_NAME,
    MANIFEST_NAME,
    SmoothingArtifact,
    default_smoothing_dir,
    load_smoothing,
)
from .config import (
    atomic_write_json,
    atomic_write_text,
    environment_info,
    generator_config,
    git_info,
    sha256_file,
    utc_now_iso,
)
from .heldout import HELDOUT_SPLIT, check_preregistration
from .llm import LLMClient
from .models import LevelsSource, Task, load_tasks, resolve_levels
from .prompts import SMOOTH_SYSTEM
from .wish import smooth_wish

#: Splits the R2 pilot smooths.  ``heldout`` is deliberately absent: it is R3-only.
SMOOTHING_SPLITS = ("train", "pilot")
#: The detector needs exactly this many train wishes before an R2 refit is valid.
TRAIN_TARGET = 500
PILOT_TARGET = 100


def _read_existing(path: Path) -> dict[str, dict]:
    """Lenient reader for resume; a torn final line after a disconnect is ignored."""
    records: dict[str, dict] = {}
    if not path.is_file():
        return records
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and value.get("task_key") and value.get("smoothed_wish"):
            records[str(value["task_key"])] = value
    return records


def _smooth_one(task: Task, llm: LLMClient) -> dict:
    """Smooth one task's wish and return its artifact record."""
    started = time.monotonic()
    raw = str(task.wish).strip()
    smoothed = smooth_wish(
        llm,
        raw,
        meta={"task_key": task.key, "split": task.split, "source": task.source},
    )
    fallback = not smoothed or smoothed == raw
    return {
        "task_key": task.key,
        "split": task.split,
        "source": task.source,
        "source_task_id": task.source_task_id,
        "raw_wish": raw,
        "smoothed_wish": smoothed or raw,
        "changed": (smoothed or raw) != raw,
        "fallback": fallback,
        "model": llm.config.model,
        "created_at": utc_now_iso(),
        "duration_s": round(time.monotonic() - started, 3),
    }


def _read_manifest(output_dir: Path) -> dict:
    """Return the manifest beside the records, or ``{}`` when there is none."""
    manifest_path = output_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        return {}
    value = json.loads(manifest_path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


def _holds_heldout(output_dir: Path) -> bool:
    """Report whether ``output_dir`` already holds held-out records or a preregistration."""
    if _read_manifest(output_dir).get("preregistration") is not None:
        return True
    records = _read_existing(output_dir / ARTIFACT_NAME)
    return any(record.get("split") == HELDOUT_SPLIT for record in records.values())


def _check_force(output_dir: Path, *, heldout_selected: bool) -> None:
    """Refuse ``force`` wherever it would re-smooth or delete held-out wishes.

    Held-out wishes are smoothed once (``docs/preregistration-heldout.md``) and a resumed
    ``runner final`` requires the exact artifact hash it started with, so they are never
    replaced: not by a forced held-out invocation, and not by a forced train/pilot
    invocation pointed at a directory that holds them.  Runs before anything is deleted.
    """
    if heldout_selected:
        raise ValueError(
            "--force cannot re-smooth held-out wishes: they are smoothed once under the "
            "preregistration; rerun without --force to resume the same artifact"
        )
    if _holds_heldout(output_dir):
        raise ValueError(
            f"{output_dir} holds held-out wishes smoothed under a preregistration; --force "
            "would delete them, so use another --output"
        )


def _check_resume(
    output_dir: Path,
    existing: dict[str, dict],
    tasks: list[Task],
    levels: LevelsSource | None,
    preregistration: Mapping[str, str] | None = None,
) -> None:
    """Refuse to reuse records made from other levels, wishes or preregistration.

    Held-out records are reused only when the manifest beside them records the same
    preregistration SHA-256 as this invocation; a missing or different identity is refused,
    because reusing them would relabel wishes with a preregistration they were not smoothed
    under (and ``runner final`` trusts that label).  Train/pilot invocations may not append
    to a directory that holds held-out records.
    """
    manifest = _read_manifest(output_dir)
    heldout_existing = any(record.get("split") == HELDOUT_SPLIT for record in existing.values())
    if preregistration is not None:
        recorded = manifest.get("preregistration")
        recorded_sha = recorded.get("sha256") if isinstance(recorded, Mapping) else None
        if recorded_sha != preregistration.get("sha256"):
            raise RuntimeError(
                f"{output_dir} holds {len(existing)} smoothed record(s) made under "
                f"preregistration {recorded!r}, not sha256 {preregistration.get('sha256')}; "
                "held-out wishes are reused only under the preregistration they were smoothed "
                "under"
            )
    elif heldout_existing or manifest.get("preregistration") is not None:
        raise RuntimeError(
            f"{output_dir} holds held-out wishes smoothed under a preregistration; use "
            "another --output for train/pilot smoothing"
        )
    if levels is not None and manifest:
        previous = manifest.get("levels") or {}
        current = levels.identity()
        if previous and previous.get("tasks_sha256") != current["tasks_sha256"]:
            raise RuntimeError(
                f"{output_dir} holds wishes smoothed from {previous.get('tasks_path')} "
                f"({previous.get('tasks_sha256')}), not {current['tasks_path']} "
                f"({current['tasks_sha256']}); use another --output or rerun with --force"
            )
    stale = [
        task.key
        for task in tasks
        if task.key in existing
        and (
            existing[task.key].get("raw_wish") != str(task.wish).strip()
            or existing[task.key].get("split") != task.split
        )
    ]
    if stale:
        raise RuntimeError(
            f"{len(stale)} existing smoothed record(s) were made from a different wish or "
            f"split ({', '.join(stale[:5])}); use another --output or rerun with --force"
        )


def smooth_tasks(
    tasks: list[Task],
    llm: LLMClient,
    output_dir: Path,
    *,
    workers: int = 1,
    force: bool = False,
    levels: LevelsSource | None = None,
    preregistration: Mapping[str, str] | None = None,
    progress: Callable[[str], object] = print,
) -> SmoothingArtifact:
    """Smooth ``tasks`` into ``output_dir/wishes.jsonl``; resume from existing records.

    ``levels`` names the artifact the tasks came from; when given, its paths and SHA-256s
    are recorded in the manifest under ``levels``.  Existing records are reused only when
    they were made from the same levels and still match each task's wish and split;
    anything else needs ``force``.  Held-out tasks are refused unless the checked
    ``preregistration`` identity is given; it is recorded in the manifest (before the first
    endpoint call), existing held-out records are reused only under the same identity, and
    ``force`` never replaces held-out wishes.
    """
    heldout_keys = [task.key for task in tasks if task.split == HELDOUT_SPLIT]
    if heldout_keys and preregistration is None:
        raise ValueError(
            f"{len(heldout_keys)} held-out wish(es) selected; held-out smoothing needs "
            "--confirm-heldout and a preregistration"
        )
    output_dir = Path(output_dir)
    if force:
        _check_force(output_dir, heldout_selected=bool(heldout_keys) or preregistration is not None)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / ARTIFACT_NAME
    if force:
        # Clear the old manifest with the old records: an interrupted forced run must not
        # leave the previous levels identity next to records made from the new levels.
        for stale in (artifact_path, output_dir / MANIFEST_NAME):
            if stale.exists():
                stale.unlink()
    existing = {} if force else _read_existing(artifact_path)
    if existing:
        _check_resume(output_dir, existing, tasks, levels, preregistration)
    elif preregistration is not None:
        # Record the preregistration (and levels) before the first endpoint call, so a
        # session killed mid-run leaves its identity beside the partial records and the
        # resume check above can prove they were smoothed under the same preregistration.
        initial: dict = {
            "format_version": 1,
            "phase": "R4",
            "created_at": utc_now_iso(),
            "complete": False,
            "preregistration": dict(preregistration),
        }
        if levels is not None:
            initial["levels"] = levels.identity()
        atomic_write_json(output_dir / MANIFEST_NAME, initial)

    pending = [task for task in tasks if task.key not in existing]
    fallback_count = sum(1 for record in existing.values() if record.get("fallback"))
    done_count = len(existing)
    lock = threading.Lock()
    failures: list[str] = []

    with artifact_path.open("a", encoding="utf-8") as handle:

        def job(task: Task) -> dict:
            record = _smooth_one(task, llm)
            line = json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
            with lock:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
            return record

        if pending:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
                futures = {executor.submit(job, task): task for task in pending}
                for future in as_completed(futures):
                    task = futures[future]
                    try:
                        record = future.result()
                    except Exception as exc:  # noqa: BLE001 - keep going, report at end
                        failures.append(f"{task.key}: {type(exc).__name__}: {exc}")
                        progress(f"smoothing FAILED {task.key}: {exc}")
                        continue
                    done_count += 1
                    if record["fallback"]:
                        fallback_count += 1
                    if done_count % 10 == 0 or done_count == len(tasks):
                        progress(
                            f"smoothing [{done_count}/{len(tasks)}] {task.key} "
                            f"fallback={record['fallback']}"
                        )
        elif tasks:
            progress(f"all {len(tasks)} selected wishes already smoothed; nothing to do")

    records = _read_existing(artifact_path)
    ordered = [records[key] for key in sorted(records)]
    atomic_write_text(
        artifact_path,
        "\n".join(json.dumps(record, sort_keys=True, ensure_ascii=False) for record in ordered)
        + ("\n" if ordered else ""),
    )
    artifact = load_smoothing(artifact_path)
    selected_keys = {task.key for task in tasks}
    covered = selected_keys & set(artifact.records)
    complete = covered == selected_keys
    manifest = {
        "format_version": 1,
        "phase": "R2",
        "created_at": utc_now_iso(),
        "git": git_info(),
        "environment": environment_info(),
        "endpoint": {
            **llm.config.safe_identity,
            "temperature": llm.temperature,
            "top_p": llm.top_p,
        },
        "prompt": {
            "system": SMOOTH_SYSTEM,
        },
        "splits_requested": sorted({task.split for task in tasks}),
        "tasks_requested": len(tasks),
        "tasks_completed": len(covered),
        "tasks_missing": sorted(selected_keys - covered)[:20],
        "complete": bool(complete and not failures),
        "failures": failures[:20],
        "fallbacks": fallback_count,
        "artifact": {
            "file": ARTIFACT_NAME,
            "sha256": artifact.sha256,
            "records": len(artifact.records),
        },
    }
    if levels is not None:
        manifest["levels"] = levels.identity()
    if preregistration is not None:
        manifest["phase"] = "R4"
        manifest["preregistration"] = dict(preregistration)
    atomic_write_json(output_dir / MANIFEST_NAME, manifest)
    # Reload so the returned artifact carries the manifest just written (the JSONL hash
    # cannot change when only the sibling manifest is added).
    artifact = load_smoothing(artifact_path)
    if failures:
        raise RuntimeError(
            f"{len(failures)} wish(es) failed to smooth; see "
            f"{output_dir / MANIFEST_NAME}: {failures[:3]}"
        )
    if not complete:
        missing = sorted(selected_keys - covered)
        raise RuntimeError(
            f"smoothing incomplete: {len(missing)} selected task(s) have no record "
            f"({', '.join(missing[:5])}); rerun to resume"
        )
    progress(
        f"smoothing complete: {len(covered)} records, {fallback_count} fallbacks, "
        f"artifact {artifact_path}"
    )
    progress(f"artifact sha256: {artifact.sha256}")
    return artifact


def _select_tasks(
    splits: list[str],
    *,
    tasks_path: Path | None = None,
    limit: int | None = None,
    confirm_heldout: bool = False,
) -> list[Task]:
    """Load the record-only tasks of the requested splits.

    ``heldout`` is refused unless ``confirm_heldout`` is set, and then it must be the only
    split.
    """
    allowed = set(SMOOTHING_SPLITS)
    if HELDOUT_SPLIT in splits:
        if not confirm_heldout:
            raise SystemExit(
                "refusing to smooth the held-out split; that split belongs to the "
                "preregistered final run (--confirm-heldout --preregistration)"
            )
        if set(splits) != {HELDOUT_SPLIT}:
            raise SystemExit("held-out smoothing takes only --splits heldout")
        allowed = {HELDOUT_SPLIT}
    unknown = sorted(set(splits) - allowed)
    if unknown:
        raise SystemExit(
            f"unknown smoothing split(s) {unknown}; choose from {list(SMOOTHING_SPLITS)}"
        )
    tasks: list[Task] = []
    for split in splits:
        tasks.extend(load_tasks(split=split, tasks_path=tasks_path, require_derived=False))
    tasks.sort(key=lambda task: task.key)
    if limit is not None:
        tasks = tasks[: max(0, limit)]
    if not tasks:
        raise SystemExit("no tasks selected for smoothing")
    return tasks


def main(argv: list[str] | None = None) -> int:
    """Smooth the selected splits' wishes against the configured endpoint (CLI entry)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(SMOOTHING_SPLITS),
        help="splits to smooth (default: train pilot)",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="smoke-test only")
    parser.add_argument("--tasks", nargs="*", default=None, help="explicit task keys")
    parser.add_argument("--force", action="store_true", help="re-smooth completed tasks")
    parser.add_argument(
        "--levels",
        type=Path,
        default=None,
        metavar="LEVELS_DIR",
        help="levels artifact to smooth, e.g. results/levels-v2 (default: results/levels)",
    )
    parser.add_argument(
        "--confirm-heldout",
        action="store_true",
        help="allow --splits heldout for the preregistered final run",
    )
    parser.add_argument(
        "--preregistration",
        type=Path,
        default=None,
        metavar="PATH",
        help="preregistration naming the run id and levels SHA-256 (held-out only)",
    )
    args = parser.parse_args(argv)

    try:
        levels = resolve_levels(args.levels)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    tasks = _select_tasks(
        args.splits,
        tasks_path=levels.tasks_path,
        limit=args.limit,
        confirm_heldout=args.confirm_heldout,
    )
    preregistration = None
    if HELDOUT_SPLIT in args.splits:
        if args.preregistration is None:
            raise SystemExit("held-out smoothing needs --preregistration PATH")
        try:
            preregistration = check_preregistration(
                args.preregistration,
                run_id=args.run_id,
                levels_sha256=sha256_file(levels.tasks_path),
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    if args.tasks:
        wanted = set(args.tasks)
        tasks = [task for task in tasks if task.key in wanted]
        found = {task.key for task in tasks}
        missing = wanted - found
        if missing:
            raise SystemExit(f"task keys not found: {sorted(missing)}")
    output = Path(args.output) if args.output else default_smoothing_dir(args.run_id)

    counts = {split: sum(1 for task in tasks if task.split == split) for split in args.splits}
    print(
        f"R2 L3 smoothing: run_id={args.run_id} splits={counts} workers={args.workers}",
        flush=True,
    )
    llm = LLMClient(generator_config(), temperature=0.0, top_p=1.0)
    print(f"endpoint: {llm.config.safe_identity}", flush=True)
    print(f"sampling: temperature={llm.temperature}, top_p={llm.top_p}", flush=True)
    print(f"output: {output}", flush=True)
    print(f"levels: {levels.identity()['tasks_path']}", flush=True)
    if "train" in counts and counts["train"] != TRAIN_TARGET:
        print(
            f"warning: {counts['train']} train tasks selected, expected {TRAIN_TARGET}; "
            "the smoothed detector refit needs all 500",
            flush=True,
        )
    if "pilot" in counts and counts["pilot"] != PILOT_TARGET:
        print(
            f"warning: {counts['pilot']} pilot tasks selected, expected {PILOT_TARGET}",
            flush=True,
        )

    smooth_tasks(
        tasks,
        llm,
        output,
        workers=max(1, args.workers),
        force=args.force,
        levels=levels,
        preregistration=preregistration,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "PILOT_TARGET",
    "SMOOTHING_SPLITS",
    "TRAIN_TARGET",
    "main",
    "smooth_tasks",
]
