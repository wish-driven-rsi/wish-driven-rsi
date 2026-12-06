"""Exploratory model-swap comparison: r5 (Qwen3-14B) against r3 (Qwen3-8B) on the pilot.

r5 (``r5-qwen14b``) repeats the r3 development pilot design on the five primary conditions
(B1, H0, H2, H3, DISCARD), the same 100 pinned pilot tasks, 3 samples and seed 20261121,
with only the served model swapped.  The committed r3 smoothed wishes and the frozen v2
detector are reused, so the questions H3/DISCARD ask are the same.  The generator endpoint
also serves the stakeholder simulator and the H3 self-check, so those roles change model
with it.  This comparison is **exploratory and not preregistered**.

r5 is sharded by sample index (one shard per sample), so a run stopped at the compute cap
after k shards holds the same k complete sample indices for every condition and task.  The
analysis finds those indices, refuses uneven or partial coverage, and restricts r3 to the
same tasks and sample indices, so both runs are paired by task and sample index.  The
indices used are reported.

Statistics (all on task-level means over those sample indices, ``pass_at_1`` as recorded,
the pilot convention of :mod:`wishrec.harness.bootstrap`):

* per-condition pass@1 of both runs over the paired tasks;
* the per-condition model difference ``run - baseline`` paired by task;
* the four contrasts of the r4 primary family (B1-H0, H2-H0, H3-H0, H3-DISCARD) within
  each run, and their change ``(a-b)_run - (a-b)_baseline`` paired by task.

Every interval is a percentile interval from one shared task-index matrix
(:func:`~wishrec.harness.bootstrap.bootstrap_indices`, 2,000 resamples, seed 20261121), so
the statistics resample the same tasks together.  No multiplicity correction is applied.

Before any statistic is computed, the two run manifests are compared: the seed, the sample
indices, the levels SHA-256, the turn cap, the question budget, the smoothing artifact, the
detector identity and the generator settings (every recorded ``generator`` field except the
model name and the endpoint address: temperature, top_p, enable_thinking, the tool
transport) must be equal, and the swapped run's tasks must be a subset of the baseline's.
A mismatch is refused, because the comparison would no longer be a paired model swap.  The
generator model and the harness source hash are recorded as changed or informational
fields.

Run from the repository root after the r5 run is complete:

    PYTHONPATH=src uv run python -m wishrec.analysis.model_swap \
        results/runs/r5-qwen14b/results.jsonl \
        --baseline results/runs/r3-pilot/results.jsonl \
        --expected-tasks 100 --output-dir results/analysis-r5

It writes ``model_swap.{json,md}``.  Both are deterministic for the same inputs.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..harness.bootstrap import (
    BOOTSTRAP_SEED,
    RESAMPLES,
    bootstrap_indices,
    paired_interval,
)
from ..harness.config import read_jsonl
from . import dumps_deterministic, fmt, round_or_none, sha256_file

#: The five primary conditions run in r5, in report order.
SWAP_CONDITIONS: tuple[str, ...] = ("B1", "H0", "H2", "H3", "DISCARD")
#: B1-H0 (the specification gap) and the three clarification contrasts of the r4 family.
SWAP_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("B1", "H0"),
    ("H2", "H0"),
    ("H3", "H0"),
    ("H3", "DISCARD"),
)
#: Config fields that must be equal for the comparison to be a paired model swap.
HELD_FIXED_SCALARS: tuple[str, ...] = (
    "seed",
    "sample_indices",
    "levels_tasks_sha256",
    "turn_cap",
    "question_budget",
)
#: Fields of the ``smoothing`` and ``detector`` identities compared (paths are ignored).
HELD_FIXED_IDENTITIES: dict[str, tuple[str, ...]] = {
    "smoothing": ("sha256", "model", "records"),
    "detector": ("sha256",),
}
#: Generator fields allowed to differ: the swapped model and the address that serves it.
#: Every other recorded generator setting (temperature, top_p, enable_thinking, the tool
#: transport, a token limit if one is recorded) must equal the baseline's.
GENERATOR_MAY_DIFFER: tuple[str, ...] = ("model", "base_url")
DEFAULT_OUTPUT_DIR = Path("results/analysis-r5")
OUTPUT_STEM = "model_swap"


def _load_config(results_path: Path) -> dict[str, Any]:
    """Return the run config from the ``manifest.json`` beside ``results_path``."""
    manifest_path = Path(results_path).parent / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"no manifest beside {results_path}: {manifest_path} is missing")
    config = json.loads(manifest_path.read_text(encoding="utf-8")).get("config")
    if not isinstance(config, dict):
        raise ValueError(f"{manifest_path}: no config block")
    return config


def _generator_settings(config: dict[str, Any]) -> dict[str, Any] | None:
    """Return the recorded generator settings other than :data:`GENERATOR_MAY_DIFFER`.

    Returns ``None`` when the config has no ``generator`` block, so the settings cannot be
    shown to be equal.
    """
    generator = config.get("generator")
    if not isinstance(generator, dict):
        return None
    return {key: value for key, value in generator.items() if key not in GENERATOR_MAY_DIFFER}


def check_held_fixed(run_config: dict[str, Any], baseline_config: dict[str, Any]) -> dict:
    """Compare the held-fixed inputs of two run configs; raise on any difference.

    Besides the scalars and identities above, the generator settings (every recorded
    ``generator`` field except the model name and the endpoint address) must be equal, so the
    comparison changes only the served model.  A field recorded by one run and not the other
    counts as a difference.

    Returns the per-field record written to the analysis under ``held_fixed``.
    """
    held: dict[str, Any] = {}
    problems: list[str] = []
    for field in HELD_FIXED_SCALARS:
        run_value, baseline_value = run_config.get(field), baseline_config.get(field)
        equal = run_value == baseline_value and run_value is not None
        held[field] = {"run": run_value, "baseline": baseline_value, "equal": equal}
        if not equal:
            problems.append(f"{field}: {run_value!r} != {baseline_value!r}")
    for field, keys in HELD_FIXED_IDENTITIES.items():
        run_identity = {key: (run_config.get(field) or {}).get(key) for key in keys}
        baseline_identity = {key: (baseline_config.get(field) or {}).get(key) for key in keys}
        equal = run_identity == baseline_identity and run_identity.get("sha256") is not None
        held[field] = {"run": run_identity, "baseline": baseline_identity, "equal": equal}
        if not equal:
            problems.append(f"{field}: {run_identity} != {baseline_identity}")
    run_settings = _generator_settings(run_config)
    baseline_settings = _generator_settings(baseline_config)
    equal = run_settings is not None and run_settings == baseline_settings
    held["generator_settings"] = {
        "run": run_settings,
        "baseline": baseline_settings,
        "equal": equal,
        "may_differ": list(GENERATOR_MAY_DIFFER),
    }
    if not equal:
        problems.append(f"generator settings: {run_settings} != {baseline_settings}")
    run_keys = set(run_config.get("task_keys") or [])
    baseline_keys = set(baseline_config.get("task_keys") or [])
    subset = bool(run_keys) and run_keys <= baseline_keys
    held["task_keys"] = {
        "run": len(run_keys),
        "baseline": len(baseline_keys),
        "run_subset_of_baseline": subset,
    }
    if not subset:
        problems.append(f"task_keys: {len(run_keys - baseline_keys)} run task(s) not in baseline")
    if problems:
        detail = "; ".join(problems)
        raise ValueError(f"not a paired model swap; held-fixed inputs differ: {detail}")
    return held


def _interval(differences: np.ndarray, indices: np.ndarray, alpha: float) -> dict[str, Any]:
    """Mean of paired task differences with its percentile bootstrap interval."""
    low, high = paired_interval(differences, indices, alpha=alpha)
    return {
        "difference": round_or_none(float(differences.mean())),
        "ci_low": round_or_none(low),
        "ci_high": round_or_none(high),
        "excludes_zero": bool(low > 0.0 or high < 0.0),
    }


#: ``units[condition][task][sample_index]`` is that unit's recorded pass@1 (0.0 or 1.0).
Units = dict[str, dict[str, dict[int, float]]]


def _load_units(results_path: Path) -> Units:
    """Read ``results.jsonl`` into per-unit pass@1 values, refusing duplicate units."""
    units: Units = {}
    for row in read_jsonl(results_path):
        try:
            condition = str(row["condition"])
            task = str(row["task_key"])
            sample = int(row["sample_index"])
            passed = row.get("pass_at_1", row.get("pass"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{results_path}: malformed result row") from exc
        if passed is None:
            raise ValueError(f"{results_path}: row without pass/pass_at_1")
        per_task = units.setdefault(condition, {}).setdefault(task, {})
        if sample in per_task:
            raise ValueError(f"{results_path}: duplicate unit {(condition, task, sample)}")
        per_task[sample] = float(bool(passed))
    if not units:
        raise ValueError(f"{results_path}: no result rows")
    return units


def completed_sample_indices(
    units: Units, conditions: Sequence[str], planned_tasks: Sequence[str] | None = None
) -> tuple[list[str], list[int]]:
    """Return the run's tasks and the sample indices every (condition, task) completed.

    r5 is sharded by sample index (``--shards`` equal to ``--samples``), so a run stopped at
    the compute cap after k shards holds the same k complete sample indices for every
    condition and task.  Anything else (a condition missing tasks, or a task with a
    different set of sample indices) is a partial shard and is refused.

    ``planned_tasks`` (the manifest's task keys) closes the remaining gap: a task whose units
    all errored has no stored result, so uniformity among stored tasks cannot see it.  Every
    planned task must then hold every completed sample index under every condition.
    """
    tasks = sorted(units[conditions[0]])
    for name in conditions:
        if sorted(units[name]) != tasks:
            missing = sorted(set(tasks) - set(units[name]))
            extra = sorted(set(units[name]) - set(tasks))
            raise ValueError(
                f"run condition {name} covers different tasks than {conditions[0]} "
                f"(missing {missing[:3]}, extra {extra[:3]}); a shard is incomplete"
            )
    coverage = {
        (name, task): tuple(sorted(units[name][task])) for name in conditions for task in tasks
    }
    distinct = sorted(set(coverage.values()))
    if len(distinct) != 1:
        examples = {
            indices: next(unit for unit, seen in coverage.items() if seen == indices)
            for indices in distinct[:3]
        }
        raise ValueError(
            f"uneven sample coverage in the run: sample-index sets {distinct} "
            f"(e.g. {examples}); only complete sample-index shards can be compared"
        )
    if planned_tasks is not None:
        absent = sorted(set(planned_tasks) - set(tasks))
        if absent:
            raise ValueError(
                f"{len(absent)} planned task(s) have no stored result for the completed "
                f"sample indices {list(distinct[0])} (e.g. {absent[:3]}); retry the errored "
                "units on resume before analysing"
            )
    return tasks, list(distinct[0])


def _task_means(
    units: Units, name: str, tasks: Sequence[str], indices: Sequence[int], label: str
) -> np.ndarray:
    """Task-level means of ``name`` over exactly ``indices``; refuse a missing unit."""
    means = []
    for task in tasks:
        per_task = units[name].get(task, {})
        missing = [index for index in indices if index not in per_task]
        if missing:
            raise ValueError(
                f"{label} lacks sample index(es) {missing} of {name} {task}; the comparison "
                "is paired by task and sample index"
            )
        means.append(float(np.mean([per_task[index] for index in indices])))
    return np.array(means, dtype=float)


def analyse(
    results: Path,
    baseline: Path,
    *,
    conditions: Sequence[str] = SWAP_CONDITIONS,
    contrasts: Sequence[tuple[str, str]] = SWAP_CONTRASTS,
    resamples: int = RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
    expected_tasks: int | None = None,
    check_manifests: bool = True,
) -> dict[str, Any]:
    """Compare the swapped-model run ``results`` with ``baseline`` on the run's tasks.

    ``check_manifests`` reads ``manifest.json`` beside each results file and refuses a
    comparison whose held-fixed inputs differ (see :func:`check_held_fixed`).
    """
    results, baseline = Path(results), Path(baseline)
    missing_contrast = sorted({name for pair in contrasts for name in pair} - set(conditions))
    if missing_contrast:
        raise ValueError(f"contrasts reference conditions outside the set: {missing_contrast}")

    held_fixed = None
    run_config: dict[str, Any] = {}
    baseline_config: dict[str, Any] = {}
    if check_manifests:
        run_config = _load_config(results)
        baseline_config = _load_config(baseline)
        held_fixed = check_held_fixed(run_config, baseline_config)

    run_units = _load_units(results)
    base_units = _load_units(baseline)
    for label, units in (("run", run_units), ("baseline", base_units)):
        absent = [name for name in conditions if name not in units]
        if absent:
            raise ValueError(f"{label} results lack condition(s) {absent}")

    planned = run_config.get("task_keys") if check_manifests else None
    tasks, sample_indices = completed_sample_indices(
        run_units, conditions, [str(key) for key in planned] if planned else None
    )
    if expected_tasks is not None and len(tasks) != expected_tasks:
        raise ValueError(f"expected {expected_tasks} tasks in the run, found {len(tasks)}")
    outside = sorted(set(tasks) - set(base_units[conditions[0]]))
    if outside:
        raise ValueError(
            f"{len(outside)} run task(s) are absent from the baseline results "
            f"(e.g. {outside[:3]}); the comparison is paired by task"
        )
    if check_manifests:
        declared = run_config.get("sample_indices") or []
        undeclared = sorted(set(sample_indices) - set(declared))
        if undeclared:
            raise ValueError(
                f"run sample indices {undeclared} are not in the manifest's sample_indices "
                f"{declared}"
            )

    indices = bootstrap_indices(len(tasks), resamples, seed)
    run_vectors = {
        name: _task_means(run_units, name, tasks, sample_indices, "run") for name in conditions
    }
    base_vectors = {
        name: _task_means(base_units, name, tasks, sample_indices, "baseline")
        for name in conditions
    }
    pass_at_1: dict[str, Any] = {}
    for name in conditions:
        run_vector, base_vector = run_vectors[name], base_vectors[name]
        pass_at_1[name] = {
            "run": round_or_none(float(run_vector.mean())),
            "baseline": round_or_none(float(base_vector.mean())),
            **_interval(run_vector - base_vector, indices, alpha),
        }

    contrast_items = []
    for a, b in contrasts:
        run_diff = run_vectors[a] - run_vectors[b]
        base_diff = base_vectors[a] - base_vectors[b]
        contrast_items.append(
            {
                "name": f"{a}-{b}",
                "a": a,
                "b": b,
                "run": _interval(run_diff, indices, alpha),
                "baseline": _interval(base_diff, indices, alpha),
                "change": _interval(run_diff - base_diff, indices, alpha),
            }
        )

    run_model = (run_config.get("generator") or {}).get("model") if run_config else None
    base_model = (baseline_config.get("generator") or {}).get("model") if baseline_config else None
    changed = None
    if check_manifests:
        changed = {
            "generator_model": {"run": run_model, "baseline": base_model},
            "harness_source_hash_equal": run_config.get("harness_source_hash")
            == baseline_config.get("harness_source_hash"),
        }

    return {
        "format_version": 1,
        "exploratory": True,
        "preregistered": False,
        "run": {
            "label": run_config.get("run_id") or results.parent.name,
            "results": str(results),
            "results_sha256": sha256_file(results),
            "model": run_model,
            "samples": len(sample_indices),
        },
        "baseline": {
            "label": baseline_config.get("run_id") or baseline.parent.name,
            "results": str(baseline),
            "results_sha256": sha256_file(baseline),
            "model": base_model,
            "samples": len(sample_indices),
            "tasks_available": len(base_units[conditions[0]]),
        },
        "tasks": len(tasks),
        "sample_indices": sample_indices,
        "conditions": list(conditions),
        "pass_at_1": pass_at_1,
        "contrasts": contrast_items,
        "held_fixed": held_fixed,
        "changed": changed,
        "bootstrap": {
            "unit": "task",
            "paired": True,
            "statistic": "mean of task-level pass@1 differences",
            "resamples": resamples,
            "seed": seed,
            "interval": "percentile",
            "alpha": alpha,
            "shared_indices": True,
            "multiplicity_correction": None,
        },
        "notes": [
            "Exploratory, not preregistered: no decision rule or multiplicity correction.",
            (
                "Task-level means average each task's samples; pass_at_1 is used as recorded "
                "(the pilot convention), so a capped unit keeps its final-workspace outcome."
            ),
            (
                "The generator endpoint also serves the stakeholder simulator and the H3 "
                "self-check, so the swap changes those roles too; the smoothed wishes and the "
                "detector are held fixed."
            ),
            (
                "Both runs are restricted to the run's tasks and to the sample indices the run "
                "completed for every condition and task (paired by task and sample index) "
                "before any statistic is computed."
            ),
        ],
    }


def _pp(value: float | None) -> str:
    return "—" if value is None else f"{100.0 * value:+.1f}"


def _ci(item: dict[str, Any]) -> str:
    return f"[{_pp(item['ci_low'])}, {_pp(item['ci_high'])}]"


def _level(alpha: float) -> str:
    """Return the confidence level of a ``1 - alpha`` interval as a label, e.g. ``95%``."""
    return f"{round(100.0 * (1.0 - alpha), 6):g}%"


def render_markdown(analysis: dict[str, Any]) -> str:
    """Render the comparison as Markdown tables (percentage points for differences).

    The interval labels are derived from ``analysis["bootstrap"]["alpha"]``.
    """
    run, baseline = analysis["run"], analysis["baseline"]
    level = _level(analysis["bootstrap"]["alpha"])
    pair = f"{run['label']} minus {baseline['label']}"
    lines = [
        f"# Exploratory model swap: {run['label']} vs {baseline['label']}",
        "",
        (
            "Exploratory, not preregistered. "
            f"Run model: `{run['model']}`; baseline model: `{baseline['model']}`. "
            f"{analysis['tasks']} paired tasks, sample indices {analysis['sample_indices']} "
            f"({run['samples']} per task in both runs); paired task-level "
            f"bootstrap ({analysis['bootstrap']['resamples']} resamples, seed "
            f"{analysis['bootstrap']['seed']}, shared indices, {level} percentile intervals, no "
            "multiplicity correction)."
        ),
        "",
        f"## Per-condition pass@1 and the model difference ({pair})",
        "",
        f"| condition | {baseline['label']} | {run['label']} | difference (pp) | {level} CI (pp) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in analysis["conditions"]:
        item = analysis["pass_at_1"][name]
        lines.append(
            f"| {name} | {fmt(item['baseline'])} | {fmt(item['run'])} | "
            f"{_pp(item['difference'])} | {_ci(item)} |"
        )
    lines += [
        "",
        f"## Contrasts within each run and their change ({pair})",
        "",
        (
            f"| contrast | {baseline['label']} (pp) | {level} CI | {run['label']} (pp) | "
            f"{level} CI | change (pp) | {level} CI |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in analysis["contrasts"]:
        lines.append(
            f"| {item['name']} | {_pp(item['baseline']['difference'])} | "
            f"{_ci(item['baseline'])} | {_pp(item['run']['difference'])} | {_ci(item['run'])} | "
            f"{_pp(item['change']['difference'])} | {_ci(item['change'])} |"
        )
    held = analysis.get("held_fixed")
    lines += ["", "## Held fixed", ""]
    if held is None:
        lines.append("Manifests were not checked (`--no-manifest-check`).")
    else:
        for field, record in held.items():
            if field == "task_keys":
                lines.append(
                    f"- task_keys: {record['run']} run tasks, all in the baseline's "
                    f"{record['baseline']}"
                )
            else:
                lines.append(f"- {field}: equal (`{json.dumps(record['run'], sort_keys=True)}`)")
        changed = analysis.get("changed") or {}
        lines.append(
            "- harness source hash equal: "
            f"{changed.get('harness_source_hash_equal')} (informational only)"
        )
    lines += ["", "## Notes", ""]
    lines += [f"- {note}" for note in analysis["notes"]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Write ``model_swap.{json,md}`` for a swapped-model run against its baseline."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("results", type=Path, help="results.jsonl of the swapped-model run")
    parser.add_argument(
        "--baseline", type=Path, required=True, help="results.jsonl of the baseline run (r3)"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--expected-tasks", type=int, default=None)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument(
        "--no-manifest-check",
        action="store_true",
        help="skip the held-fixed manifest comparison (fixtures only; never for r5)",
    )
    args = parser.parse_args(argv)
    try:
        analysis = analyse(
            args.results,
            args.baseline,
            resamples=args.resamples,
            seed=args.seed,
            expected_tasks=args.expected_tasks,
            check_manifests=not args.no_manifest_check,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / f"{OUTPUT_STEM}.json").write_text(
        dumps_deterministic(analysis), encoding="utf-8"
    )
    markdown = render_markdown(analysis)
    (args.output_dir / f"{OUTPUT_STEM}.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_OUTPUT_DIR",
    "GENERATOR_MAY_DIFFER",
    "HELD_FIXED_IDENTITIES",
    "HELD_FIXED_SCALARS",
    "SWAP_CONDITIONS",
    "SWAP_CONTRASTS",
    "analyse",
    "check_held_fixed",
    "completed_sample_indices",
    "main",
    "render_markdown",
]
