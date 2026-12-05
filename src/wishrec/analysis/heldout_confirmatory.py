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

Cap rule.  Section 5 of the preregistration scores a unit that hits the turn cap
(``turn_cap_hit``) or the context cap (``context_cap_hit``) as a failure (pass = 0), even
when its final workspace passes the hidden tests.  The runner records the final-workspace
outcome in ``pass_at_1``, so the primary analysis (``cap_rule="preregistered"``) zeroes
every capped unit before the task means are computed.  The script as first committed
reused :func:`wishrec.harness.bootstrap.load_task_means`, which takes ``pass_at_1`` as is;
that discrepancy was fixed before any held-out statistic was computed (issue #63).  The CLI
also writes the final-workspace scoring (``cap_rule="final_workspace"``) as a sensitivity
analysis.

Run from the repository root after the held-out run is complete:

    PYTHONPATH=src uv run python -m wishrec.analysis.heldout_confirmatory \
        results/runs/r4-heldout/results.jsonl --output-dir results/runs/r4-heldout

It writes ``confirmatory.{json,md}`` (primary, preregistered cap rule) and
``confirmatory_final_workspace.{json,md}`` (sensitivity, final-workspace cap rule).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np

from ..harness.bootstrap import (
    BOOTSTRAP_SEED,
    CONTRASTS,
    RESAMPLES,
    bootstrap_indices,
    paired_interval,
)
from ..harness.config import read_jsonl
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

#: How a unit that hit the turn or context cap is scored.  ``preregistered`` (section 5 of
#: the preregistration, the primary analysis) scores it 0; ``final_workspace`` keeps the
#: hidden-test outcome of its final workspace (sensitivity analysis only).
CapRule = Literal["preregistered", "final_workspace"]
CAP_RULES: tuple[str, ...] = get_args(CapRule)
#: Result-row fields whose truth marks a capped unit (written by ``runner._compact``).
CAP_FIELDS: tuple[str, ...] = ("turn_cap_hit", "context_cap_hit")
#: Output file stem per cap rule, as written by :func:`main`.
OUTPUT_STEMS: dict[str, str] = {
    "preregistered": "confirmatory",
    "final_workspace": "confirmatory_final_workspace",
}


@dataclass(frozen=True)
class CappedTaskMeans:
    """Task-level pass@1 after a cap rule, with the per-condition rescoring counts.

    ``task_means`` and ``sample_counts`` have the shapes returned by
    :func:`wishrec.harness.bootstrap.load_task_means`.  ``capped_units[c]`` counts the units
    of condition ``c`` with a cap field set; ``capped_passes_zeroed[c]`` counts those whose
    recorded pass was turned into a failure by the cap rule (always 0 for
    ``final_workspace``).
    """

    cap_rule: str
    task_means: dict[str, dict[str, float]]
    sample_counts: dict[str, dict[str, int]]
    capped_units: dict[str, int]
    capped_passes_zeroed: dict[str, int]


def load_capped_task_means(results_path: Path, *, cap_rule: CapRule) -> CappedTaskMeans:
    """Aggregate ``results.jsonl`` to task-level pass@1 under ``cap_rule``.

    The row validation and aggregation follow :func:`wishrec.harness.bootstrap.load_task_means`
    (malformed rows, missing pass values, duplicate units, unequal sample counts and unequal
    task sets are refused); with ``cap_rule="final_workspace"`` the task means are identical
    to it.  Every row must carry both :data:`CAP_FIELDS`: a row without them cannot be scored
    under section 5, so it is refused rather than silently counted as uncapped.
    """
    if cap_rule not in CAP_RULES:
        raise ValueError(f"unknown cap_rule {cap_rule!r}; expected one of {list(CAP_RULES)}")
    results_path = Path(results_path)
    groups: dict[str, dict[str, list[float]]] = {}
    capped_units: dict[str, int] = {}
    zeroed: dict[str, int] = {}
    seen: set[tuple[str, str, int]] = set()
    for line_number, row in enumerate(read_jsonl(results_path), start=1):
        try:
            condition = str(row["condition"])
            task = str(row["task_key"])
            sample = int(row["sample_index"])
            passed = row.get("pass_at_1", row.get("pass"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{results_path}: malformed result row") from exc
        if passed is None:
            raise ValueError(f"{results_path}: row without pass/pass_at_1")
        absent = [field for field in CAP_FIELDS if field not in row]
        if absent:
            raise ValueError(
                f"{results_path}: row {line_number} ({condition}, {task}, sample {sample}) "
                f"lacks cap field(s) {absent}; section 5 of the preregistration scores capped "
                "units as failures, so every row must record turn_cap_hit and context_cap_hit"
            )
        key = (condition, task, sample)
        if key in seen:
            raise ValueError(f"{results_path}: duplicate unit {key}")
        seen.add(key)
        capped_units.setdefault(condition, 0)
        zeroed.setdefault(condition, 0)
        score = float(bool(passed))
        if any(bool(row[field]) for field in CAP_FIELDS):
            capped_units[condition] += 1
            if cap_rule == "preregistered" and score > 0.0:
                zeroed[condition] += 1
                score = 0.0
        groups.setdefault(condition, {}).setdefault(task, []).append(score)

    if not groups:
        raise ValueError(f"{results_path}: no result rows")
    task_means = {
        condition: {task: float(sum(values) / len(values)) for task, values in per_task.items()}
        for condition, per_task in groups.items()
    }
    sample_counts = {
        condition: {task: len(values) for task, values in per_task.items()}
        for condition, per_task in groups.items()
    }
    observed_counts = {count for per_task in sample_counts.values() for count in per_task.values()}
    if len(observed_counts) > 1:
        raise ValueError(
            f"{results_path}: every task must have the same sample count in every condition "
            f"(found sample counts {sorted(observed_counts)})"
        )
    task_sets = {condition: set(per_task) for condition, per_task in task_means.items()}
    first = next(iter(task_sets.values()))
    for condition, task_set in task_sets.items():
        if task_set != first:
            missing = sorted(first - task_set)[:3]
            extra = sorted(task_set - first)[:3]
            raise ValueError(
                f"{results_path}: condition {condition} has a different task set "
                f"(missing {missing}, extra {extra})"
            )
    return CappedTaskMeans(
        cap_rule=cap_rule,
        task_means=task_means,
        sample_counts=sample_counts,
        capped_units=dict(sorted(capped_units.items())),
        capped_passes_zeroed=dict(sorted(zeroed.items())),
    )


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
    cap_rule: CapRule = "preregistered",
) -> dict[str, Any]:
    """Apply the preregistered decision rules to a complete held-out ``results.jsonl``.

    With ``expected_task_keys`` (the held-out split from the levels artifact), the unit
    table must cover exactly those tasks; a right-sized set with a substituted task is
    refused, not analysed.  ``cap_rule`` selects how capped units are scored (see
    :data:`CapRule`); the default is the preregistered rule, under which they fail.
    """
    results_path = Path(results_path)
    scored = load_capped_task_means(results_path, cap_rule=cap_rule)
    task_means, sample_counts = scored.task_means, scored.sample_counts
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
        "cap_rule": cap_rule,
        "capped_units": scored.capped_units,
        "capped_passes_zeroed": scored.capped_passes_zeroed,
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


#: Primary-report note on the cap-rule fix (issue #63).
DEVIATION_NOTE = (
    "## Deviation from the committed script\n\n"
    "The confirmatory script committed with the preregistration did not apply section 5: "
    "it took each unit's recorded pass@1 as is, so a unit that hit the turn or context cap "
    "but whose final workspace passed the hidden tests counted as a pass. Section 5 scores "
    "such a unit as a failure. The script was fixed to follow the preregistration before any "
    "held-out statistic was computed (issue #63). The final-workspace rule is reported as a "
    "sensitivity analysis in `confirmatory_final_workspace.md`.\n"
)


def render_markdown(analysis: dict[str, Any]) -> str:
    """Render the confirmatory analysis as Markdown.

    The primary (``preregistered``) report carries :data:`DEVIATION_NOTE`; the
    ``final_workspace`` report is titled as a sensitivity analysis.
    """
    cap_rule = analysis["cap_rule"]
    title = (
        "# Held-out confirmatory analysis (preregistered)"
        if cap_rule == "preregistered"
        else "# Held-out confirmatory analysis: final-workspace sensitivity (not preregistered)"
    )
    rule_text = (
        "capped units scored as failures (preregistration section 5)"
        if cap_rule == "preregistered"
        else "capped units keep their final-workspace hidden-test outcome"
    )
    capped = ", ".join(
        f"{name} {count} ({analysis['capped_passes_zeroed'][name]} passes zeroed)"
        for name, count in analysis["capped_units"].items()
    )
    lines = [
        title,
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
        f"- Cap rule `{cap_rule}`: {rule_text}",
        f"- Capped units per condition: {capped}",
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
    if cap_rule == "preregistered":
        lines.extend(["", DEVIATION_NOTE.rstrip("\n")])
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Write the primary and the final-workspace sensitivity reports (CLI entry).

    The preregistered cap rule goes to ``confirmatory.{json,md}``; the final-workspace rule
    goes to ``confirmatory_final_workspace.{json,md}``.  Only the primary report is printed.
    """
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
    expected_task_keys = heldout_task_keys(args.levels_tasks)
    rules: tuple[CapRule, ...] = ("preregistered", "final_workspace")
    analyses = {
        rule: analyse(
            args.results,
            expected_tasks=args.expected_tasks,
            expected_task_keys=expected_task_keys,
            cap_rule=rule,
        )
        for rule in rules
    }
    output_dir = args.output_dir or args.results.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    for rule, analysis in analyses.items():
        stem = OUTPUT_STEMS[rule]
        (output_dir / f"{stem}.json").write_text(dumps_deterministic(analysis), encoding="utf-8")
        (output_dir / f"{stem}.md").write_text(render_markdown(analysis), encoding="utf-8")
    print(render_markdown(analyses["preregistered"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ALPHA",
    "BOOTSTRAP_SEED",
    "CAP_FIELDS",
    "CAP_RULES",
    "DEVIATION_NOTE",
    "OUTPUT_STEMS",
    "PRIMARY_CONTRASTS",
    "PRIMARY_NAMES",
    "RESAMPLES",
    "CapRule",
    "CappedTaskMeans",
    "analyse",
    "bootstrap_p_value",
    "heldout_task_keys",
    "holm_adjust",
    "load_capped_task_means",
    "main",
    "render_markdown",
]
