"""Preregistered confirmatory analysis of the held-out evaluation (r4).

This module is frozen with ``docs/preregistration-heldout.md`` before any held-out unit
exists.  It reads the held-out run's ``results.jsonl`` and applies the preregistered
decision rules to the four primary contrasts:

========== =============================================================
contrast   question
========== =============================================================
B1-H0      does the full specification beat the plain wish loop?
H3-H0      does detector-targeted clarification recover performance?
H2-H0      does generic clarification recover performance?
H3-DISCARD do the stakeholder's answers (not just the questions) matter?
========== =============================================================

Each contrast is the mean over tasks of the task-level pass@1 difference (each task's
three samples averaged first), with the paired percentile bootstrap of
:mod:`wishrec.harness.bootstrap`: one shared index matrix of 2,000 resamples drawn with
seed ``20261121``.  The two-sided bootstrap p-value is ``2 * min(P*(mean <= 0),
P*(mean >= 0))`` over those resamples, capped at 1.  Holm's step-down procedure controls
the family-wise error rate at 0.05 over the four contrasts.  A contrast is ``confirmed``
when its Holm-adjusted p-value is at most 0.05 and the difference is positive,
``reversed`` when it is significant in the other direction, and ``not confirmed``
otherwise.  Each contrast also reports its unadjusted 95% interval and its interval at
the Holm level of its rank.

Secondary, descriptive outputs: every condition's pass@1, the recovery fraction
``(pass@1(c) - pass@1(H0)) / (pass@1(B1) - pass@1(H0))`` of H2, H3 and DISCARD (reported
only when the B1-H0 gap is confirmed), and unadjusted intervals for every other contrast
of :data:`wishrec.harness.bootstrap.CONTRASTS` whose conditions were run (exploratory).

Run from the repository root after the held-out run is complete:

    PYTHONPATH=src uv run python -m wishrec.analysis.heldout_confirmatory \
        results/runs/r4-heldout/results.jsonl --output-dir results/runs/r4-heldout
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..harness.bootstrap import (
    BOOTSTRAP_SEED,
    CONTRASTS,
    RESAMPLES,
    bootstrap_indices,
    load_task_means,
    paired_interval,
)
from . import dumps_deterministic, round_or_none, sha256_file

#: Preregistered primary family, in report order.
PRIMARY_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("B1", "H0"),
    ("H3", "H0"),
    ("H2", "H0"),
    ("H3", "DISCARD"),
)
PRIMARY_NAMES: tuple[str, ...] = tuple(f"{a}-{b}" for a, b in PRIMARY_CONTRASTS)
#: Conditions whose recovery fraction is reported.
RECOVERY_CONDITIONS: tuple[str, ...] = ("H2", "H3", "DISCARD")
ALPHA = 0.05
EXPECTED_TASKS = 300
EXPECTED_SAMPLES = 3
#: Levels records whose ``split`` labels define the held-out task set.
DEFAULT_LEVELS_TASKS = Path("results/levels-v2/tasks.jsonl")


def heldout_task_keys(levels_tasks: Path) -> frozenset[str]:
    """Task keys labelled ``heldout`` in a levels ``tasks.jsonl`` (the reference set)."""
    keys = set()
    for line in Path(levels_tasks).read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record.get("split") == "heldout":
                keys.add(str(record["key"]))
    return frozenset(keys)


def bootstrap_p_value(resampled_means: Sequence[float] | np.ndarray) -> float:
    """Two-sided bootstrap p-value of a zero mean: ``2 * min(P*(<= 0), P*(>= 0))``, capped."""
    values = np.asarray(resampled_means, dtype=float)
    if values.size == 0:
        raise ValueError("no resampled means")
    below = float((values <= 0.0).mean())
    above = float((values >= 0.0).mean())
    return min(1.0, 2.0 * min(below, above))


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in the input order."""
    count = len(p_values)
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [0.0] * count
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * float(p_values[index])))
        adjusted[index] = running
    return adjusted


def _differences(task_means: dict[str, dict[str, float]], a: str, b: str) -> np.ndarray:
    tasks = sorted(task_means[a])
    return np.array([task_means[a][task] - task_means[b][task] for task in tasks], dtype=float)


def analyse(
    results_path: Path,
    *,
    expected_tasks: int = EXPECTED_TASKS,
    expected_samples: int = EXPECTED_SAMPLES,
    resamples: int = RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = ALPHA,
    expected_task_keys: Collection[str] | None = None,
) -> dict[str, Any]:
    """Apply the preregistered decision rules to a complete held-out ``results.jsonl``.

    With ``expected_task_keys`` (the held-out split from the levels artifact), the unit
    table must cover exactly those tasks; a right-sized set with a substituted task is
    refused, not analysed.
    """
    results_path = Path(results_path)
    task_means, sample_counts = load_task_means(results_path)
    missing = sorted({name for pair in PRIMARY_CONTRASTS for name in pair} - set(task_means))
    if missing:
        raise ValueError(f"{results_path}: primary condition(s) missing: {missing}")
    tasks = sorted(task_means["H0"])
    for condition in sorted({name for pair in PRIMARY_CONTRASTS for name in pair}):
        if set(task_means[condition]) != set(tasks):
            raise ValueError(f"{results_path}: {condition} task set differs from H0's")
    if expected_task_keys is not None and set(tasks) != set(expected_task_keys):
        outside = sorted(set(tasks) - set(expected_task_keys))
        absent = sorted(set(expected_task_keys) - set(tasks))
        raise ValueError(
            f"{results_path}: task keys do not match the held-out split "
            f"(not held-out: {outside[:5]}, missing: {absent[:5]})"
        )
    if len(tasks) != expected_tasks:
        raise ValueError(
            f"{results_path}: {len(tasks)} tasks, expected {expected_tasks} tasks; "
            "the confirmatory analysis runs only on the complete held-out run"
        )
    counts = {count for per_task in sample_counts.values() for count in per_task.values()}
    if counts != {expected_samples}:
        raise ValueError(f"{results_path}: samples per task {sorted(counts)}, expected 3")

    indices = bootstrap_indices(len(tasks), resamples, seed)
    pass_at_1 = {
        condition: float(np.mean([per_task[task] for task in tasks]))
        for condition, per_task in sorted(task_means.items())
    }

    primary: list[dict[str, Any]] = []
    primary_differences: list[np.ndarray] = []
    p_values: list[float] = []
    for a, b in PRIMARY_CONTRASTS:
        differences = _differences(task_means, a, b)
        p_value = bootstrap_p_value(differences[indices].mean(axis=1))
        primary_differences.append(differences)
        p_values.append(p_value)
        low, high = paired_interval(differences, indices, alpha=alpha)
        primary.append(
            {
                "name": f"{a}-{b}",
                "a": a,
                "b": b,
                "difference": float(differences.mean()),
                "ci_low": low,
                "ci_high": high,
                "p_value": p_value,
            }
        )
    adjusted = holm_adjust(p_values)
    order = sorted(range(len(primary)), key=lambda index: p_values[index])
    for rank, index in enumerate(order):
        item = primary[index]
        level = alpha / (len(primary) - rank)
        holm_low, holm_high = paired_interval(primary_differences[index], indices, alpha=level)
        item["holm_p_value"] = adjusted[index]
        item["holm_rank"] = rank + 1
        item["holm_level"] = level
        item["holm_ci_low"] = holm_low
        item["holm_ci_high"] = holm_high
        significant = adjusted[index] <= alpha
        if significant and item["difference"] > 0:
            item["decision"] = "confirmed"
        elif significant and item["difference"] < 0:
            item["decision"] = "reversed"
        else:
            item["decision"] = "not confirmed"
    for item in primary:
        for key in ("difference", "ci_low", "ci_high", "p_value", "holm_p_value"):
            item[key] = round_or_none(item[key])
        for key in ("holm_level", "holm_ci_low", "holm_ci_high"):
            item[key] = round_or_none(item[key])

    decisions = {item["name"]: item["decision"] for item in primary}
    gap = decisions["B1-H0"] == "confirmed"
    gap_size = pass_at_1["B1"] - pass_at_1["H0"]
    recovery = {
        condition: (
            round((pass_at_1[condition] - pass_at_1["H0"]) / gap_size, 4)
            if gap and gap_size > 0
            else None
        )
        for condition in RECOVERY_CONDITIONS
    }

    exploratory = []
    for a, b in CONTRASTS:
        if (a, b) in PRIMARY_CONTRASTS or (b, a) in PRIMARY_CONTRASTS:
            continue
        if a not in task_means or b not in task_means:
            continue
        differences = _differences(task_means, a, b)
        low, high = paired_interval(differences, indices, alpha=alpha)
        exploratory.append(
            {
                "name": f"{a}-{b}",
                "difference": round_or_none(float(differences.mean())),
                "ci_low": round_or_none(low),
                "ci_high": round_or_none(high),
            }
        )

    return {
        "format_version": 1,
        "results": str(results_path),
        "results_sha256": sha256_file(results_path),
        "tasks": len(tasks),
        "samples_per_task": expected_samples,
        "bootstrap": {"resamples": resamples, "seed": seed, "interval": "percentile"},
        "alpha": alpha,
        "multiplicity": "Holm step-down over the primary family",
        "pass_at_1": {name: round(value, 6) for name, value in pass_at_1.items()},
        "primary": primary,
        "claims": {
            "gap_established": gap,
            "clarification_recovers": decisions["H3-H0"] == "confirmed"
            or decisions["H2-H0"] == "confirmed",
            "targeted_recovers": decisions["H3-H0"] == "confirmed",
            "generic_recovers": decisions["H2-H0"] == "confirmed",
            "answers_matter": decisions["H3-DISCARD"] == "confirmed",
        },
        "recovery": recovery,
        "exploratory": exploratory,
    }


def _pp(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:+.1f}"


def render_markdown(analysis: dict[str, Any]) -> str:
    """Render the confirmatory analysis as Markdown."""
    lines = [
        "# Held-out confirmatory analysis (preregistered)",
        "",
        (
            f"- Source: `{analysis['results']}` (sha256 `{analysis['results_sha256']}`); "
            f"{analysis['tasks']} tasks x {analysis['samples_per_task']} samples"
        ),
        (
            f"- Paired percentile bootstrap, {analysis['bootstrap']['resamples']} resamples, "
            f"seed {analysis['bootstrap']['seed']}; Holm over the "
            f"{len(analysis['primary'])} primary contrasts at alpha {analysis['alpha']}"
        ),
        "",
        "| condition | pass@1 |",
        "| --- | --- |",
        *[f"| {name} | {value * 100:.1f} |" for name, value in analysis["pass_at_1"].items()],
        "",
        (
            "| contrast | difference (pp) | 95% CI (pp) | p | Holm p | Holm-level CI (pp) "
            "| decision |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    lines.extend(
        f"| {item['name']} | {_pp(item['difference'])} | "
        f"[{_pp(item['ci_low'])}, {_pp(item['ci_high'])}] | {item['p_value']:.4f} | "
        f"{item['holm_p_value']:.4f} | "
        f"[{_pp(item['holm_ci_low'])}, {_pp(item['holm_ci_high'])}] | {item['decision']} |"
        for item in analysis["primary"]
    )
    lines.extend(["", "## Claims", ""])
    lines.extend(f"- {name}: {value}" for name, value in analysis["claims"].items())
    lines.extend(["", "## Recovery (descriptive; only when the gap is confirmed)", ""])
    lines.extend(
        f"- {name}: {'n/a' if value is None else f'{value:.3f}'}"
        for name, value in analysis["recovery"].items()
    )
    if analysis["exploratory"]:
        lines.extend(
            [
                "",
                "## Exploratory contrasts (unadjusted)",
                "",
                "| contrast | difference (pp) | 95% CI (pp) |",
                "| --- | --- | --- |",
            ]
        )
        lines.extend(
            f"| {item['name']} | {_pp(item['difference'])} | "
            f"[{_pp(item['ci_low'])}, {_pp(item['ci_high'])}] |"
            for item in analysis["exploratory"]
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Write ``confirmatory.json`` and ``confirmatory.md`` (CLI entry)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("results", type=Path, help="results.jsonl of the held-out run")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--expected-tasks", type=int, default=EXPECTED_TASKS)
    parser.add_argument(
        "--levels-tasks",
        type=Path,
        default=DEFAULT_LEVELS_TASKS,
        help="levels tasks.jsonl whose heldout split the results must match exactly",
    )
    args = parser.parse_args(argv)
    analysis = analyse(
        args.results,
        expected_tasks=args.expected_tasks,
        expected_task_keys=heldout_task_keys(args.levels_tasks),
    )
    output_dir = args.output_dir or args.results.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "confirmatory.json").write_text(dumps_deterministic(analysis), encoding="utf-8")
    markdown = render_markdown(analysis)
    (output_dir / "confirmatory.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ALPHA",
    "BOOTSTRAP_SEED",
    "PRIMARY_CONTRASTS",
    "PRIMARY_NAMES",
    "RESAMPLES",
    "analyse",
    "bootstrap_p_value",
    "heldout_task_keys",
    "holm_adjust",
    "main",
    "render_markdown",
]
