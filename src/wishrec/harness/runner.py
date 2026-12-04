"""Resumable smoke/pilot runner.

R1 never calls the runner against a GPU endpoint; the ticket's tests use the same code
with a local fake endpoint.  R2 runs ``python -m wishrec.harness.runner pilot`` against the
operator's vLLM server, one unit per (condition, task, sample), with complete per-unit
traces and cached results so an interrupted GPU session can resume.

The runner never uses the held-out split for a pilot.  ``pilot`` selects only R0's disjoint
100-task pilot split; ``--split heldout`` is refused by ``smoke``, ``pilot`` and ``run``, and
:func:`run_units` refuses held-out tasks unless a preregistration is attached.

The final evaluation has its own guarded subcommand, ``final`` (see
:mod:`wishrec.harness.heldout` and ``docs/preregistration-heldout.md``).  It runs only the
held-out split and refuses to start unless ``--confirm-heldout`` is given; the
``--preregistration`` file exists and names the run id, the levels SHA-256 and the detector
SHA-256; the detector path and its file SHA-256 are given explicitly and match; and the
held-out smoothed wishes were made under the same preregistration.  The preregistration's
SHA-256 enters the run config, and ``--force`` or a different config on an existing run
directory is refused.  It defaults to the preregistered plan: five conditions, three samples
and seed 20261204.

``--levels``/``--derived`` select the levels artifact (default: the committed v1
``results/levels``); the run manifest records its paths and SHA-256s under ``levels``, and
a run directory is never resumed on a different levels artifact without ``--force``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ..smoothing import SmoothingArtifact, load_smoothing
from .conditions import Condition, resolve_conditions
from .config import (
    GENERATOR_SEED,
    QUESTION_BUDGET,
    TURN_CAP,
    atomic_write_json,
    atomic_write_text,
    environment_info,
    frontier_config,
    generator_config,
    git_info,
    harness_source_hash,
    sha256_file,
    sha256_text,
    utc_now_iso,
)
from .detector import (
    QuestionSelector,
    TrainedDetector,
    default_model_path,
    load_default_detector,
    load_detector,
)
from .heldout import (
    HELDOUT_CONDITIONS,
    HELDOUT_RUN_ID,
    HELDOUT_SAMPLES,
    HELDOUT_SEED,
    HELDOUT_SPLIT,
    check_preregistration,
    check_smoothing_preregistration,
)
from .llm import LLMClient
from .loop import run_unit
from .models import LevelsSource, Task, load_tasks, resolve_levels

DEFAULT_OUTPUT_DIR = Path("results/runs")
CONDITION_SPLIT_NOTE = {"B1": "L0", "B2": "direct 5 samples", "B3": "direct frontier"}


def sibling_contexts(tasks: list[Task], *, k: int = 5) -> dict[str, list[dict]]:
    """Five target-excluding siblings with canonical code and example doctests.

    The context is informational, like nearby functions in a codebase.  It comes only from
    committed fields and the derived canonical solutions; no hidden test is ever included.
    """
    by_source: dict[str, list[Task]] = {}
    for task in tasks:
        by_source.setdefault(task.source, []).append(task)
    contexts: dict[str, list[dict]] = {}
    for target in tasks:
        pool = sorted(
            [task for task in by_source[target.source] if task.key != target.key],
            key=lambda task: task.key,
        )
        if not pool:
            contexts[target.key] = []
            continue
        start = int(sha256_text(target.key)[:8], 16) % len(pool)
        chosen: list[Task] = []
        for offset in range(len(pool)):
            candidate = pool[(start + offset) % len(pool)]
            if candidate.key not in {task.key for task in chosen}:
                chosen.append(candidate)
            if len(chosen) >= k:
                break
        contexts[target.key] = [
            {
                "key": task.key,
                "entry_point": task.entry_point,
                "code": task.canonical_solution.strip(),
                "doctests": _doctest_block(task),
            }
            for task in chosen
        ]
    return contexts


def _doctest_block(task: Task) -> str:
    examples = str(task.fields.get("examples") or "").strip()
    if examples:
        return examples
    if task.visible_asserts.strip():
        return "# visible assertions from a sibling task\n" + "\n".join(
            f"# {line}" for line in task.visible_asserts.splitlines()
        )
    return ""


def unit_key(condition: Condition, task: Task, sample_index: int) -> str:
    """Return the ``condition/sample/task`` key that identifies one unit."""
    return f"{condition.name}/{sample_index}/{task.key}"


def unit_path(run_dir: Path, condition: Condition, task: Task, sample_index: int) -> Path:
    """Return the JSON file a unit's result is written to inside ``run_dir``."""
    safe_key = task.key.replace("/", "__")
    return run_dir / "units" / condition.name / str(sample_index) / f"{safe_key}.json"


def _config_hash(config: dict) -> str:
    return sha256_text(json.dumps(config, sort_keys=True, ensure_ascii=False))


#: Detector fields that define the questions a run will ask.  Timestamps, git metadata
#: and absolute paths are deliberately excluded so a deterministic refit on a new session
#: keeps the same identity (and a resumed shard is not rejected for a new created_at).
DETECTOR_IDENTITY_FIELDS = (
    "labels",
    "head",
    "calibrators",
    "threshold",
)


def detector_identity(detector_path: Path | None = None) -> dict:
    """Identify the detector artifact a run will use by its learned content."""
    path = Path(detector_path) if detector_path is not None else default_model_path()
    identity: dict = {"path": str(path), "sha256": None, "present": path.is_file()}
    if not path.is_file():
        return identity
    try:
        model = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return identity
    encoder = model.get("encoder") or {}
    policy = model.get("policy") or {}
    training = model.get("training") or {}
    data = model.get("data") or {}
    smoothing = training.get("smoothing") or {}
    semantic = {field: model.get(field) for field in DETECTOR_IDENTITY_FIELDS}
    semantic["encoder"] = {
        field: encoder.get(field) for field in ("model", "revision", "dimension")
    }
    semantic["policy"] = {
        field: policy.get(field) for field in ("utility", "threshold_calibration")
    }
    semantic["training"] = {
        field: training.get(field) for field in ("seed", "folds", "l2", "epochs", "learning_rate")
    }
    semantic["smoothing_sha256"] = smoothing.get("sha256")
    semantic["tasks_sha256"] = data.get("tasks_sha256")
    identity["sha256"] = sha256_text(json.dumps(semantic, sort_keys=True, ensure_ascii=False))
    identity["file_sha256"] = sha256_file(path)
    return identity


def build_config(
    tasks: list[Task],
    conditions: list[Condition],
    samples: int,
    *,
    run_id: str,
    seed: int = GENERATOR_SEED,
    smoothing: SmoothingArtifact | None = None,
    detector_path: Path | None = None,
    levels: LevelsSource | None = None,
    preregistration: dict | None = None,
) -> dict:
    """Return the run config whose hash decides whether stored units can be resumed.

    The levels ``tasks.jsonl`` SHA-256 is part of the config: v2 pins the v1 pilot keys, so
    the task keys alone cannot tell units made from different levels apart.  A held-out run
    adds ``split`` and its ``preregistration`` identity; pilot configs (and their hashes)
    are unchanged.
    """
    levels = levels if levels is not None else resolve_levels()
    config = {
        "run_id": run_id,
        "task_keys": [task.key for task in tasks],
        "conditions": [condition.name for condition in conditions],
        "sample_indices": list(range(max(1, samples))),
        "seed": seed,
        "turn_cap": TURN_CAP,
        "question_budget": QUESTION_BUDGET,
        "generator": generator_config().safe_identity,
        "frontier": frontier_config().safe_identity,
        "harness_source_hash": harness_source_hash(),
        "levels_tasks_sha256": sha256_file(levels.tasks_path),
        "smoothing": smoothing.identity() if smoothing is not None else None,
        "detector": {
            key: value
            for key, value in detector_identity(detector_path).items()
            if key != "file_sha256"
        },
        "condition_descriptions": {
            condition.name: condition.description for condition in conditions
        },
    }
    if preregistration is not None:
        config["split"] = HELDOUT_SPLIT
        config["preregistration"] = dict(preregistration)
    return config


def _compact(result: dict) -> dict:
    return {
        "condition": result["condition"],
        "task_key": result["task_key"],
        "sample_index": result.get("sample_index", 0),
        "pass": bool(result.get("pass")),
        "pass_at_1": bool(result.get("pass_at_1", result.get("pass"))),
        "bucket": result.get("bucket"),
        "turns": result.get("turns", 0),
        "questions": result.get("questions", 0),
        "turn_cap_hit": result.get("turn_cap_hit", False),
        "context_cap_hit": result.get("context_cap_hit", False),
        "api_error": result.get("api_error", ""),
        "duration_s": result.get("duration_s", 0.0),
        "totals": result.get("totals", {}),
    }


def summarise(
    run_dir: Path,
    config: dict,
    *,
    planned_units: int | None = None,
    config_hash: str | None = None,
) -> tuple[dict, str]:
    """Summarise the stored units of one run directory; return the summary and Markdown.

    With ``config_hash``, units written under another config (for example from other
    levels before a forced partial rerun) are left out, as ``results.jsonl`` leaves them.
    """
    conditions = config["conditions"]
    summaries: dict[str, dict] = {}
    total_units = 0
    for condition_name in conditions:
        units = []
        directory = run_dir / "units" / condition_name
        if directory.exists():
            allowed_tasks = set(config.get("task_keys", []))
            allowed_samples = set(config.get("sample_indices", []))
            for path in sorted(directory.rglob("*.json")):
                try:
                    unit = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if allowed_tasks and unit.get("task_key") not in allowed_tasks:
                    continue
                if allowed_samples and unit.get("sample_index", 0) not in allowed_samples:
                    continue
                if config_hash is not None and unit.get("config_hash") != config_hash:
                    continue  # left over from another config (e.g. other levels)
                if unit.get("api_error"):
                    continue  # scored on the stub; the unit is missing, not a failure
                units.append(unit)
        total_units += len(units)
        passes = sum(1 for unit in units if unit.get("pass"))
        pass_at_1 = sum(1 for unit in units if unit.get("pass_at_1", unit.get("pass")))
        buckets: dict[str, int] = {}
        for unit in units:
            if unit.get("pass"):
                continue
            bucket = str(unit.get("bucket", "unknown"))
            buckets[bucket] = buckets.get(bucket, 0) + 1
        tokens = {
            "input": sum(int(unit.get("totals", {}).get("input_tokens", 0) or 0) for unit in units),
            "output": sum(
                int(unit.get("totals", {}).get("output_tokens", 0) or 0) for unit in units
            ),
        }
        summaries[condition_name] = {
            "units": len(units),
            "passes": passes,
            "pass_rate": round(passes / len(units), 4) if units else None,
            "pass_at_1": round(pass_at_1 / len(units), 4) if units else None,
            "avg_turns": round(
                sum(int(unit.get("turns", 0) or 0) for unit in units) / len(units), 2
            )
            if units
            else None,
            "avg_questions": round(
                sum(int(unit.get("questions", 0) or 0) for unit in units) / len(units), 2
            )
            if units
            else None,
            "turn_cap_units": sum(1 for unit in units if unit.get("turn_cap_hit")),
            "context_cap_units": sum(1 for unit in units if unit.get("context_cap_hit")),
            "buckets": buckets,
            "tokens": tokens,
        }
    expected = (
        int(planned_units)
        if planned_units is not None
        else len(config.get("task_keys", []))
        * len(conditions)
        * len(config.get("sample_indices", [0]))
    )
    summary = {
        "run_id": config.get("run_id"),
        "generated_at": utc_now_iso(),
        "config_hash": _config_hash(config),
        "conditions": summaries,
        "units": total_units,
        "planned_units": expected,
        "missing_units": max(0, expected - total_units),
        "complete": total_units >= expected,
        "smoothing": config.get("smoothing"),
        "detector": config.get("detector"),
        "task_keys": config.get("task_keys", []),
    }
    lines = [
        "# Harness run",
        "",
        f"- Run: `{config.get('run_id')}`",
        f"- Tasks: {len(config.get('task_keys', []))}",
        f"- Conditions: {', '.join(conditions)}",
        f"- Units: {total_units}/{expected}"
        + (" (complete)" if total_units >= expected else " (partial)"),
        "- Smoothed wishes: "
        + (
            f"`{(config.get('smoothing') or {}).get('sha256')}`"
            if config.get("smoothing")
            else "none (raw L3)"
        ),
        "",
        (
            "| condition | passed | pass@1 | avg turns | avg questions | cap hits "
            "| context caps | buckets |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for condition_name in conditions:
        item = summaries[condition_name]
        bucket_text = ", ".join(f"{key}:{value}" for key, value in sorted(item["buckets"].items()))
        lines.append(
            f"| {condition_name} | {item['passes']}/{item['units']} | "
            f"{item['pass_at_1']} | {item['avg_turns']} | {item['avg_questions']} | "
            f"{item['turn_cap_units']} | {item['context_cap_units']} | {bucket_text or '—'} |"
        )
    lines.extend(
        [
            "",
            "Only the development split may be used for a pilot; held-out results belong to",
            "the final R3 report.",
        ]
    )
    return summary, "\n".join(lines) + "\n"


def execute_unit(
    task: Task,
    condition: Condition,
    *,
    run_id: str,
    sample_index: int,
    seed: int,
    detector: QuestionSelector | None,
    siblings: list[dict] | None,
) -> dict:
    """Run one unit against the configured endpoint; an exception becomes an error record."""
    started = time.monotonic()
    config = frontier_config() if condition.b3 else generator_config()
    client = LLMClient(
        config,
        seed=seed + sample_index,
        purpose="b3" if condition.b3 else "generator",
    )
    try:
        result = run_unit(
            task,
            condition,
            client,
            detector=detector,
            siblings=siblings,
            seed=seed + sample_index,
            run_id=run_id,
            sample_index=sample_index,
        )
    except Exception as exc:  # noqa: BLE001 - a failed unit is an artifact
        result = {
            "condition": condition.name,
            "task_key": task.key,
            "source": task.source,
            "source_task_id": task.source_task_id,
            "entry_point": task.entry_point,
            "sample_index": sample_index,
            "seed": seed + sample_index,
            "run_id": run_id,
            "pass": False,
            "bucket": "HarnessError",
            "turns": 0,
            "questions": 0,
            "detector_questions": [],
            "follow_up_questions": [],
            "solution_written": False,
            "final_solution": "",
            "evaluation": {},
            "self_check": None,
            "llm_calls": [],
            "trace_events": [{"event": "harness_error", "error": f"{type(exc).__name__}: {exc}"}],
            "messages": [],
            "tools": {},
            "totals": {},
            "api_error": f"{type(exc).__name__}: {exc}",
            "status": "error",
        }
    result["condition"] = condition.name
    result["task_key"] = task.key
    result["run_id"] = run_id
    result["sample_index"] = sample_index
    result["duration_s"] = round(time.monotonic() - started, 3)
    return result


def _stored_unit_records(output_dir: Path, config: dict, digest: str) -> list[dict]:
    """Completed, error-free units on disk that belong to this exact configuration.

    Rebuilt from disk after every invocation so ``results.jsonl`` covers the whole run
    (all shards), not just the units executed in this session.
    """
    allowed_tasks = set(config.get("task_keys", []))
    allowed_samples = set(config.get("sample_indices", []))
    records: list[dict] = []
    for condition_name in config["conditions"]:
        directory = Path(output_dir) / "units" / condition_name
        if not directory.exists():
            continue
        for path in directory.rglob("*.json"):
            try:
                unit = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if unit.get("status") != "complete" or unit.get("config_hash") != digest:
                continue
            if unit.get("api_error"):
                continue  # re-run on resume; never a result
            if allowed_tasks and unit.get("task_key") not in allowed_tasks:
                continue
            if allowed_samples and unit.get("sample_index", 0) not in allowed_samples:
                continue
            records.append(unit)
    records.sort(
        key=lambda unit: (
            str(unit.get("condition", "")),
            int(unit.get("sample_index", 0) or 0),
            str(unit.get("task_key", "")),
        )
    )
    return records


def write_results_jsonl(output_dir: Path, records: list[dict]) -> None:
    """Write ``results.jsonl``: one compact, key-sorted row per stored unit record."""
    atomic_write_text(
        Path(output_dir) / "results.jsonl",
        "\n".join(json.dumps(_compact(record), sort_keys=True) for record in records)
        + ("\n" if records else ""),
    )


def _stored_units(output_dir: Path, config: dict, digest: str) -> int:
    return len(_stored_unit_records(output_dir, config, digest))


def run_units(
    *,
    tasks: list[Task],
    conditions: list[Condition],
    run_id: str,
    output_dir: Path,
    samples: int = 1,
    workers: int = 1,
    seed: int = GENERATOR_SEED,
    force: bool = False,
    smoothing_path: Path | None = None,
    detector_path: Path | None = None,
    shard: int = 0,
    shards: int = 1,
    levels: LevelsSource | None = None,
    preregistration: dict | None = None,
    detector_file_sha256: str | None = None,
    progress: Callable[[str], object] = print,
) -> dict:
    """Execute the planned units, skipping completed ones.

    Held-out tasks are refused unless ``preregistration`` (from :func:`run_final`) is given;
    its identity and ``detector_file_sha256`` are then written to the config and manifest.

    ``shard``/``shards`` split the *same* full plan into deterministic round-robin
    chunks without changing the config hash, so a 12-hour Colab session can run one
    chunk and a later session can run the next while still resuming per unit.  Every
    invocation rewrites the aggregate summary/report from all units already on disk.

    ``levels`` names the artifact ``tasks`` were loaded from (default: the committed v1
    levels); its identity is written to the manifest.
    """
    if not tasks:
        raise ValueError("no tasks selected")
    if not conditions:
        raise ValueError("no conditions selected")
    if shards < 1:
        raise ValueError("shards must be at least 1")
    if not 0 <= shard < shards:
        raise ValueError(f"shard must be in [0, {shards - 1}], got {shard}")
    heldout_keys = [task.key for task in tasks if task.split == HELDOUT_SPLIT]
    if heldout_keys and preregistration is None:
        raise ValueError(
            f"{len(heldout_keys)} held-out task(s) selected ({', '.join(heldout_keys[:3])}); "
            "the held-out split runs only through `runner final` with a preregistration"
        )

    levels = levels if levels is not None else resolve_levels()
    artifact = None
    if smoothing_path is not None:
        artifact = load_smoothing(smoothing_path)
        changed = artifact.apply_to_tasks(tasks, require_all=True)
        if changed != len(tasks):
            raise RuntimeError(f"smoothed wishes cover {changed}/{len(tasks)} selected tasks")

    config = build_config(
        tasks,
        conditions,
        samples,
        run_id=run_id,
        seed=seed,
        smoothing=artifact,
        detector_path=detector_path,
        levels=levels,
        preregistration=preregistration,
    )
    digest = _config_hash(config)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "manifest.json"
    previous: dict = {}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("config_hash") != digest and not force:
            raise RuntimeError(
                f"run {run_id!r} exists with config {previous.get('config_hash')} != {digest}; "
                "rerun with --force"
            )
    levels_identity = levels.identity()
    previous_levels = previous.get("levels") or {}
    if (
        previous_levels
        and previous_levels.get("tasks_sha256") != levels_identity["tasks_sha256"]
        and not force
    ):
        raise RuntimeError(
            f"run {run_id!r} was made from levels {previous_levels.get('tasks_path')} "
            f"({previous_levels.get('tasks_sha256')}); this invocation uses "
            f"{levels_identity['tasks_path']} ({levels_identity['tasks_sha256']}). "
            "Use a new run id, or rerun with --force"
        )
    shards_done = [entry for entry in (previous.get("shards") or []) if isinstance(entry, dict)]

    level_manifest = levels.manifest()
    detector: TrainedDetector | None = None
    if any(condition.targeted for condition in conditions):
        if detector_path is not None:
            detector = load_detector(Path(detector_path))
        else:
            detector = load_default_detector()
    sibling_map = (
        sibling_contexts(tasks) if any(condition.siblings for condition in conditions) else {}
    )

    planned_all = [
        (condition, task, sample_index)
        for condition in conditions
        for task in tasks
        for sample_index in range(max(1, samples))
    ]
    planned = [unit for index, unit in enumerate(planned_all) if index % shards == shard]
    manifest = {
        "run_id": run_id,
        "created_at": previous.get("created_at") or utc_now_iso(),
        "git": git_info(),
        "environment": environment_info(),
        "level_manifest_sha256": sha256_text(json.dumps(level_manifest, sort_keys=True)),
        "levels": levels_identity,
        "config": config,
        "config_hash": digest,
        "planned_units": len(planned_all),
        "shard": {"index": shard, "count": shards, "units": len(planned)},
        "shards": shards_done,
        "level": level_manifest.get("phase", "R0"),
        "status": "running",
    }
    if preregistration is not None:
        manifest["preregistration"] = dict(preregistration)
        manifest["detector_file_sha256"] = detector_file_sha256
    atomic_write_json(manifest_path, manifest)

    started = time.monotonic()
    run_started_at = utc_now_iso()
    completed = 0
    skipped = 0
    errors: list[str] = []

    def job(condition: Condition, task: Task, sample_index: int) -> tuple[str, dict]:
        path = unit_path(output_dir, condition, task, sample_index)
        if path.exists() and not force:
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
                if (
                    existing.get("status") == "complete"
                    and existing.get("config_hash") == digest
                    and not existing.get("api_error")
                ):
                    return "skipped", existing
            except (OSError, json.JSONDecodeError):
                pass
        result = execute_unit(
            task,
            condition,
            run_id=run_id,
            sample_index=sample_index,
            seed=seed,
            detector=detector,
            siblings=sibling_map.get(task.key),
        )
        result["config_hash"] = digest
        result["created_at"] = utc_now_iso()
        atomic_write_json(path, result)
        return "done", result

    result: dict | None
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(job, condition, task, sample_index): (
                condition,
                task,
                sample_index,
            )
            for condition, task, sample_index in planned
        }
        for future in as_completed(futures):
            condition, task, sample_index = futures[future]
            try:
                status, result = future.result()
            except Exception as exc:  # noqa: BLE001
                status = "error"
                result = None
                errors.append(f"{condition.name}/{task.key}/{sample_index}: {exc}")
            completed += 1
            if status == "skipped":
                skipped += 1
                progress(
                    f"[{completed}/{len(planned)}] skip {condition.name} "
                    f"{task.key} sample={sample_index}"
                )
                continue
            if result is None:
                progress(f"[{completed}/{len(planned)}] ERROR {condition.name} {task.key}")
                continue
            if result.get("api_error"):
                errors.append(f"{condition.name}/{task.key}/{sample_index}: {result['api_error']}")
            progress(
                f"[{completed}/{len(planned)}] {condition.name} {task.key} "
                f"sample={sample_index} {'PASS' if result.get('pass') else 'fail'} "
                f"turns={result.get('turns')} q={result.get('questions')}"
            )

    stored_records = _stored_unit_records(output_dir, config, digest)
    stored = len(stored_records)
    summary, report = summarise(
        output_dir, config, planned_units=len(planned_all), config_hash=digest
    )
    summary["status"] = "complete" if stored >= len(planned_all) else "partial"
    atomic_write_json(output_dir / "summary.json", summary)
    atomic_write_text(output_dir / "report.md", report)
    write_results_jsonl(output_dir, stored_records)
    shard_entry = {
        "index": shard,
        "count": shards,
        "units": len(planned),
        "started_at": run_started_at,
        "finished_at": utc_now_iso(),
        "duration_s": round(time.monotonic() - started, 1),
        "errors": len(errors),
    }
    shards_done = [
        entry
        for entry in shards_done
        if not (entry.get("index") == shard and entry.get("count") == shards)
    ]
    shards_done.append(shard_entry)
    shards_done.sort(key=lambda entry: (int(entry.get("count", 1)), int(entry.get("index", 0))))
    manifest.update(
        {
            "finished_at": utc_now_iso(),
            "status": "complete" if stored >= len(planned_all) else "partial",
            "units_completed": stored,
            "units_planned": len(planned_all),
            "units_skipped": skipped,
            "shards": shards_done,
            "errors": errors[:50],
            "duration_s": round(time.monotonic() - started, 1),
        }
    )
    atomic_write_json(manifest_path, manifest)
    progress(report)
    if stored < len(planned_all):
        progress(
            f"run incomplete: {stored}/{len(planned_all)} units stored; "
            f"surviving shards are resumable"
        )
    return {"manifest": manifest, "summary": summary, "output_dir": str(output_dir)}


def run_final(
    *,
    tasks: list[Task],
    conditions: list[Condition],
    run_id: str,
    output_dir: Path,
    preregistration: Path,
    detector_path: Path,
    detector_sha256: str,
    smoothing_path: Path,
    levels: LevelsSource,
    samples: int = HELDOUT_SAMPLES,
    seed: int = HELDOUT_SEED,
    workers: int = 1,
    shard: int = 0,
    shards: int = 1,
    force: bool = False,
    progress: Callable[[str], object] = print,
) -> dict:
    """Run the preregistered held-out evaluation; refuse anything the guards do not allow.

    Checks, in order: every task is held-out; the preregistration exists and names
    ``run_id``, the levels SHA-256 and ``detector_sha256``; the detector file matches
    ``detector_sha256``; the smoothed wishes were made under the same preregistration; and
    an existing run directory has the same config and is not being forced.  Then it calls
    :func:`run_units`, which resumes per unit and retries ``api_error`` units.
    """
    if not tasks:
        raise ValueError("no held-out tasks selected")
    other = sorted({task.split for task in tasks} - {HELDOUT_SPLIT})
    if other:
        raise ValueError(f"the final run takes only held-out tasks; got split(s) {other}")
    levels_sha256 = sha256_file(levels.tasks_path)
    identity = check_preregistration(
        Path(preregistration),
        run_id=run_id,
        levels_sha256=levels_sha256,
        detector_sha256=detector_sha256,
    )
    detector_path = Path(detector_path)
    if not detector_path.is_file():
        raise ValueError(f"detector {detector_path} does not exist")
    actual = sha256_file(detector_path)
    if actual != detector_sha256:
        raise ValueError(
            f"detector {detector_path} has SHA-256 {actual}, not the given {detector_sha256}"
        )
    artifact = load_smoothing(Path(smoothing_path))
    check_smoothing_preregistration(artifact.manifest, identity, source=str(smoothing_path))
    artifact.apply_to_tasks(tasks, require_all=True)

    output_dir = Path(output_dir)
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        if force:
            raise RuntimeError(
                f"refusing --force on the existing held-out run {output_dir}: held-out units "
                "are never re-sampled; resume without --force"
            )
        config = build_config(
            tasks,
            conditions,
            samples,
            run_id=run_id,
            seed=seed,
            smoothing=artifact,
            detector_path=detector_path,
            levels=levels,
            preregistration=identity,
        )
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("config_hash") != _config_hash(config):
            raise RuntimeError(
                f"held-out run {output_dir} was made with a different config "
                f"({previous.get('config_hash')}); the preregistered run cannot change"
            )
    return run_units(
        tasks=tasks,
        conditions=conditions,
        run_id=run_id,
        output_dir=output_dir,
        samples=samples,
        workers=workers,
        seed=seed,
        force=False,
        smoothing_path=Path(smoothing_path),
        detector_path=detector_path,
        shard=shard,
        shards=shards,
        levels=levels,
        preregistration=identity,
        detector_file_sha256=actual,
        progress=progress,
    )


def _levels_selection(args: argparse.Namespace) -> LevelsSource:
    """Return the levels artifact named by ``--levels``/``--derived`` (default: v1)."""
    try:
        return resolve_levels(getattr(args, "levels", None), getattr(args, "derived", None))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def _task_selection(args: argparse.Namespace) -> list[Task]:
    """Load the tasks selected on the command line; the held-out split is refused."""
    if args.split == "heldout":
        raise SystemExit("refusing to pilot on the held-out split; that split belongs to R3")
    levels = _levels_selection(args)
    return load_tasks(
        split=args.split,
        keys=args.tasks,
        limit=args.limit,
        tasks_path=levels.tasks_path,
        derived_root=levels.derived_root,
    )


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--conditions", nargs="*", default=None)
    parser.add_argument("--tasks", nargs="*", default=None, help="explicit task keys")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=GENERATOR_SEED)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--smoothed",
        type=Path,
        default=None,
        metavar="WISHES_JSONL",
        help="apply the R2 smoothed-L3 artifact (wishes.jsonl) before selecting tasks",
    )
    parser.add_argument(
        "--detector",
        type=Path,
        default=None,
        metavar="MODEL_JSON",
        help="detector artifact for H3/DISCARD (default results/detector/model.json)",
    )
    parser.add_argument(
        "--shard",
        type=int,
        default=0,
        help="zero-based shard index of the plan (config-stable chunking)",
    )
    parser.add_argument("--shards", type=int, default=1, help="number of shards")
    parser.add_argument(
        "--levels",
        type=Path,
        default=None,
        metavar="LEVELS_DIR",
        help="levels artifact to read, e.g. results/levels-v2 (default: results/levels)",
    )
    parser.add_argument(
        "--derived",
        type=Path,
        default=None,
        metavar="DERIVED_DIR",
        help="derived-test root (default: the levels manifest's artifacts.derived_dir)",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the planned units and endpoint identity without calling the endpoint",
    )


def _add_final(parser: argparse.ArgumentParser) -> None:
    """Arguments of ``final``: no ``--split``, ``--tasks`` or ``--limit``; inputs explicit."""
    parser.add_argument("--run-id", default=HELDOUT_RUN_ID)
    parser.add_argument(
        "--confirm-heldout",
        action="store_true",
        help="required: confirm that this is the one preregistered held-out run",
    )
    parser.add_argument("--preregistration", type=Path, required=True, metavar="PATH")
    parser.add_argument("--detector", type=Path, required=True, metavar="MODEL_JSON")
    parser.add_argument("--detector-sha256", required=True, metavar="SHA256")
    parser.add_argument(
        "--smoothed",
        type=Path,
        required=True,
        metavar="WISHES_JSONL",
        help="held-out smoothed wishes made with --confirm-heldout --preregistration",
    )
    parser.add_argument("--levels", type=Path, required=True, metavar="LEVELS_DIR")
    parser.add_argument("--derived", type=Path, default=None, metavar="DERIVED_DIR")
    parser.add_argument("--conditions", nargs="*", default=list(HELDOUT_CONDITIONS))
    parser.add_argument("--samples", type=int, default=HELDOUT_SAMPLES)
    parser.add_argument("--seed", type=int, default=HELDOUT_SEED)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--force", action="store_true", help="refused on an existing run")
    parser.add_argument("--dry-run", action="store_true")


def _main_final(args: argparse.Namespace) -> int:
    """Validate and run (or preview) the preregistered held-out evaluation."""
    if not args.confirm_heldout:
        raise SystemExit(
            "refusing the held-out split without --confirm-heldout; the final run is the "
            "one preregistered use of the held-out tasks"
        )
    levels = _levels_selection(args)
    try:
        identity = check_preregistration(
            args.preregistration,
            run_id=args.run_id,
            levels_sha256=sha256_file(levels.tasks_path),
            detector_sha256=args.detector_sha256,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    tasks = load_tasks(
        split=HELDOUT_SPLIT,
        tasks_path=levels.tasks_path,
        derived_root=levels.derived_root,
    )
    conditions = resolve_conditions(args.conditions)
    output_dir = args.output or (DEFAULT_OUTPUT_DIR / args.run_id)
    if args.dry_run:
        artifact = load_smoothing(args.smoothed)
        artifact.apply_to_tasks(tasks, require_all=True)
        config = build_config(
            tasks,
            conditions,
            args.samples,
            run_id=args.run_id,
            seed=args.seed,
            smoothing=artifact,
            detector_path=args.detector,
            levels=levels,
            preregistration=identity,
        )
        planned = len(tasks) * len(conditions) * max(1, args.samples)
        print(json.dumps({"config": config, "levels": levels.identity(), "units": planned}))
        return 0
    try:
        run_final(
            tasks=tasks,
            conditions=conditions,
            run_id=args.run_id,
            output_dir=output_dir,
            preregistration=args.preregistration,
            detector_path=args.detector,
            detector_sha256=args.detector_sha256,
            smoothing_path=args.smoothed,
            levels=levels,
            samples=args.samples,
            seed=args.seed,
            workers=args.workers,
            shard=args.shard,
            shards=args.shards,
            force=args.force,
        )
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the ``smoke``, ``pilot``, ``run`` or ``final`` subcommand (CLI entry)."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    smoke = subparsers.add_parser("smoke", help="small development-split smoke run")
    _add_common(smoke)
    smoke.add_argument("--split", default="evolution")
    pilot = subparsers.add_parser("pilot", help="R2 100-task development pilot")
    _add_common(pilot)
    pilot.set_defaults(split="pilot", samples=3)
    run = subparsers.add_parser("run", help="explicit split/conditions run")
    _add_common(run)
    run.add_argument("--split", default="pilot")
    final = subparsers.add_parser(
        "final", help="the preregistered held-out evaluation (docs/preregistration-heldout.md)"
    )
    _add_final(final)
    args = parser.parse_args(argv)
    if args.command == "final":
        return _main_final(args)

    tasks = _task_selection(args)
    levels = _levels_selection(args)
    conditions = resolve_conditions(args.conditions)
    if args.command == "pilot" and len(tasks) != 100 and args.tasks is None and args.limit is None:
        raise SystemExit(f"pilot expects 100 tasks, found {len(tasks)}")
    artifact = None
    if args.smoothed is not None:
        artifact = load_smoothing(args.smoothed)
        artifact.apply_to_tasks(tasks, require_all=True)
    output_dir = args.output or (DEFAULT_OUTPUT_DIR / args.run_id)
    config = build_config(
        tasks,
        conditions,
        args.samples,
        run_id=args.run_id,
        seed=args.seed,
        smoothing=artifact,
        detector_path=args.detector,
        levels=levels,
    )
    if args.dry_run:
        planned = len(tasks) * len(conditions) * max(1, args.samples)
        shard_units = len(
            [index for index in range(planned) if index % max(1, args.shards) == args.shard]
        )
        print(
            json.dumps(
                {
                    "config": config,
                    "levels": levels.identity(),
                    "units": planned,
                    "shard": {"index": args.shard, "count": args.shards, "units": shard_units},
                },
                indent=2,
            )
        )
        return 0
    run_units(
        tasks=tasks,
        conditions=conditions,
        run_id=args.run_id,
        output_dir=output_dir,
        samples=args.samples,
        workers=args.workers,
        seed=args.seed,
        force=args.force,
        smoothing_path=args.smoothed,
        detector_path=args.detector,
        shard=args.shard,
        shards=args.shards,
        levels=levels,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_OUTPUT_DIR",
    "build_config",
    "execute_unit",
    "main",
    "run_final",
    "run_units",
    "sibling_contexts",
    "summarise",
    "unit_key",
    "unit_path",
    "write_results_jsonl",
]
