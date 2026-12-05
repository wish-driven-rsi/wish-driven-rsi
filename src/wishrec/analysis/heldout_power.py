"""Expected precision and compute of the held-out evaluation, planned from the r3 pilot.

The final evaluation runs the 300 v2 held-out tasks.  Before any of them is touched, this
analysis asks two planning questions of the committed r3 development pilot
(``results/runs/r3-pilot/``, 100 tasks x 9 conditions x 3 samples):

1. **Precision.**  For each paired contrast ``a - b``, how wide will the 95% paired
   task-level bootstrap interval be at 300 tasks, and what is the smallest true difference
   the evaluation detects with 80% power?
2. **Compute.**  How many A100 shard-hours (and Colab compute units) does the run cost with
   the five primary conditions versus all nine?

Precision method (a planning approximation, not an inference about the held-out set):

- Each pilot task contributes one paired difference ``d_t = mean_s pass@1(a) - mean_s
  pass@1(b)`` over its three samples, exactly as in :mod:`wishrec.harness.bootstrap`.
- A simulated held-out evaluation draws 300 differences with replacement from the 100 pilot
  differences.  Its interval is the same percentile bootstrap the paper uses
  (:func:`~wishrec.harness.bootstrap.bootstrap_indices` with 2,000 resamples, then
  :func:`~wishrec.harness.bootstrap.paired_interval`).  The expected half-width is the
  median of ``(high - low) / 2`` over the simulations.
- Power uses the same simulations, centred.  A percentile interval of the mean moves with
  the data, so data whose true mean is ``delta`` have the interval ``(low - m + delta, high -
  m + delta)``, where ``m`` is the pilot mean.  Power at ``delta`` is the share of
  simulations whose shifted interval excludes 0; the minimum detectable effect (MDE) is the
  smallest ``delta`` on a 0.1 pp grid with power >= 80%.
- ``holm_worst_case`` repeats this at ``alpha / k`` for a primary family of ``k``
  contrasts, the level Holm's procedure applies to the smallest p-value.  The MDE of a
  primary contrast therefore lies between the ``alpha_0.05`` and ``holm_worst_case`` values.
- A normal approximation (``z * sd / sqrt(n)``) is reported beside the bootstrap values as
  a check.

Compute method: the r3 unit records carry each unit's wall time (``duration_s``, measured with
two concurrent workers on one GPU).  Their sum is calibrated against the measured pilot
shard-hours in ``gpu_time.json``, averaged per (condition, source) and scaled to the
held-out source mix from the levels ``stats.json`` (only counts; no held-out record is
read).

Run from the repository root:

    PYTHONPATH=src uv run python -m wishrec.analysis.heldout_power
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import NormalDist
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
from ..harness.config import read_jsonl, sha256_text
from . import dumps_deterministic, round_or_none, sha256_file

#: Inputs and output of the committed plan.
DEFAULT_RESULTS = Path("results/runs/r3-pilot/results.jsonl")
DEFAULT_GPU_TIME = Path("results/runs/r3-pilot/gpu_time.json")
DEFAULT_LEVELS_STATS = Path("results/levels-v2/stats.json")
OUTPUT_DIR = Path("results/analysis-r3")
OUTPUT_STEM = "heldout_power"

#: Held-out evaluation size and the sample count per (condition, task).
HELDOUT_TASKS = 300
SAMPLES = 3
#: Simulated held-out evaluations per contrast.
SIMULATIONS = 400
#: Target power and the effect grid (difference in pass@1, 0.1 pp steps up to 40 pp).
POWER = 0.80
ALPHA = 0.05
DELTA_GRID = np.round(np.arange(0.0, 0.4005, 0.001), 6)
#: Effects at which the power curve is reported.
CURVE_POINTS = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15)

#: Pre-registered primary family (``a - b``), in report order.
PRIMARY_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("B1", "H0"),
    ("H3", "H0"),
    ("H2", "H0"),
    ("H3", "DISCARD"),
)
#: Primary condition set and the full nine.
PRIMARY_CONDITIONS: tuple[str, ...] = ("B1", "H0", "H2", "H3", "DISCARD")
ALL_CONDITIONS: tuple[str, ...] = ("B1", "H0", "H1", "H2", "H3", "H4", "B2", "B3", "DISCARD")

#: Colab compute units charged per A100 hour (the range the operator observed).
COMPUTE_UNITS_PER_HOUR = (12.0, 13.0)


def contrast_seed(seed: int, name: str) -> int:
    """Seed for one contrast's simulations: stable per contrast name, not list position."""
    return (int(seed) + int(sha256_text(name)[:8], 16)) % (2**32)


def paired_differences(task_means: Mapping[str, Mapping[str, float]], a: str, b: str) -> np.ndarray:
    """Task-level ``a - b`` differences in sorted task order."""
    if a not in task_means or b not in task_means:
        raise ValueError(f"unknown condition in contrast {a}-{b}")
    tasks = sorted(task_means[a])
    return np.array([task_means[a][task] - task_means[b][task] for task in tasks], dtype=float)


def _mde(low: np.ndarray, high: np.ndarray, centre: float, power: float) -> float | None:
    """Smallest grid effect whose shifted intervals exclude 0 with at least ``power``."""
    for delta in DELTA_GRID:
        excluded = ((low - centre + delta) > 0.0) | ((high - centre + delta) < 0.0)
        if float(excluded.mean()) >= power:
            return float(delta)
    return None


def plan_contrast(
    differences: np.ndarray,
    *,
    tasks: int = HELDOUT_TASKS,
    simulations: int = SIMULATIONS,
    resamples: int = RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = ALPHA,
    power: float = POWER,
    family_size: int = len(PRIMARY_CONTRASTS),
) -> dict[str, Any]:
    """Plan one contrast: expected half-width, MDE and power curve at ``tasks`` tasks.

    ``differences`` are the pilot's task-level paired differences.  Each simulation draws
    ``tasks`` of them with replacement and computes the paper's percentile interval with
    one shared bootstrap index matrix, as :func:`wishrec.harness.bootstrap.build_bootstrap`
    does for its contrasts.
    """
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("differences must be a non-empty vector")
    if simulations <= 0:
        raise ValueError("simulations must be positive")
    rng = np.random.default_rng([seed, 1])  # task draws; the index matrix uses ``seed``
    indices = bootstrap_indices(tasks, resamples, seed)
    holm_alpha = alpha / max(1, family_size)
    bounds = np.empty((simulations, 2))
    holm_bounds = np.empty((simulations, 2))
    for simulation in range(simulations):
        sample = rng.choice(values, size=tasks, replace=True)
        bounds[simulation] = paired_interval(sample, indices, alpha=alpha)
        holm_bounds[simulation] = paired_interval(sample, indices, alpha=holm_alpha)

    centre = float(values.mean())
    half = (bounds[:, 1] - bounds[:, 0]) / 2.0
    curve = []
    for delta in CURVE_POINTS:
        shifted_low = bounds[:, 0] - centre + delta
        shifted_high = bounds[:, 1] - centre + delta
        excluded = (shifted_low > 0.0) | (shifted_high < 0.0)
        curve.append({"delta": delta, "power": round(float(excluded.mean()), 4)})

    sd = float(values.std(ddof=1)) if values.size > 1 else 0.0
    se = sd / float(np.sqrt(tasks))
    z_power = NormalDist().inv_cdf(power)
    z_alpha = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    z_holm = NormalDist().inv_cdf(1.0 - holm_alpha / 2.0)
    return {
        "pilot_mean": round(centre, 6),
        "pilot_sd": round(sd, 6),
        "half_width": {
            "median": round(float(np.median(half)), 6),
            "p10": round(float(np.quantile(half, 0.10)), 6),
            "p90": round(float(np.quantile(half, 0.90)), 6),
        },
        "mde": {
            "alpha_0.05": round_or_none(_mde(bounds[:, 0], bounds[:, 1], centre, power)),
            "holm_worst_case": round_or_none(
                _mde(holm_bounds[:, 0], holm_bounds[:, 1], centre, power)
            ),
        },
        "power_curve": curve,
        "normal": {
            "half_width": round(z_alpha * se, 6),
            "mde": {
                "alpha_0.05": round((z_alpha + z_power) * se, 6),
                "holm_worst_case": round((z_holm + z_power) * se, 6),
            },
        },
    }


def _source(task_key: str) -> str:
    return str(task_key).split("/", 1)[0]


def compute_estimate(
    results_path: Path,
    *,
    pilot_shard_hours: float,
    heldout_by_source: Mapping[str, int],
    samples: int = SAMPLES,
    condition_sets: Mapping[str, Sequence[str]] | None = None,
    fixed_hours: float = 0.0,
) -> dict[str, Any]:
    """Scale the pilot's per-(condition, source) unit time to the held-out evaluation.

    ``wall_factor`` converts summed unit time to GPU wall time: it is the measured pilot
    shard-hours over the summed ``duration_s`` (about 0.5 with two concurrent workers).
    ``fixed_hours`` is added once per set for install, serving, smoke and smoothing.
    """
    rows = read_jsonl(Path(results_path))
    if not rows:
        raise ValueError(f"{results_path}: no unit rows")
    durations: dict[tuple[str, str], list[float]] = {}
    tokens: dict[str, list[int]] = {}
    for row in rows:
        key = (str(row["condition"]), _source(row["task_key"]))
        duration = float(row.get("duration_s", 0.0) or 0.0)
        if not math.isfinite(duration):
            raise ValueError(f"{results_path}: non-finite duration_s {row.get('duration_s')!r}")
        durations.setdefault(key, []).append(duration)
        totals = row.get("totals") or {}
        tokens.setdefault(key[0], []).append(int(totals.get("total_tokens", 0) or 0))
    summed = sum(sum(values) for values in durations.values())
    if summed <= 0:
        raise ValueError(f"{results_path}: units carry no duration")
    if not math.isfinite(pilot_shard_hours) or pilot_shard_hours <= 0:
        raise ValueError(f"pilot_shard_hours must be finite and positive, got {pilot_shard_hours}")
    wall_factor = pilot_shard_hours * 3600.0 / summed
    conditions = sorted({condition for condition, _ in durations})
    sets = condition_sets or {
        "primary_5": PRIMARY_CONDITIONS,
        "all_9": ALL_CONDITIONS,
    }

    per_condition: dict[str, dict[str, Any]] = {}
    condition_seconds: dict[str, float] = {}
    for condition in conditions:
        seconds = 0.0
        for source, count in heldout_by_source.items():
            values = durations.get((condition, source))
            if not values:
                raise ValueError(f"no pilot units for {condition} on source {source}")
            seconds += float(np.mean(values)) * int(count) * samples * wall_factor
        condition_seconds[condition] = seconds
        unit_seconds = [
            value
            for (name, _), values in durations.items()
            if name == condition
            for value in values
        ]
        per_condition[condition] = {
            "shard_hours": round(seconds / 3600.0, 4),
            "pilot_mean_unit_s": round(float(np.mean(unit_seconds)), 3),
            "pilot_mean_tokens": round(float(np.mean(tokens[condition])), 1),
        }

    heldout_tasks = int(sum(heldout_by_source.values()))
    set_items: dict[str, dict[str, Any]] = {}
    for name, members in sets.items():
        missing = sorted(set(members) - set(per_condition))
        if missing:
            raise ValueError(f"condition set {name} names unknown conditions {missing}")
        shard_hours = sum(condition_seconds[condition] for condition in members) / 3600.0
        total = shard_hours + fixed_hours
        set_items[name] = {
            "conditions": list(members),
            "units": heldout_tasks * len(members) * samples,
            "shard_hours": round(shard_hours, 4),
            "total_gpu_hours": round(total, 4),
            "compute_units": [round(total * rate, 1) for rate in COMPUTE_UNITS_PER_HOUR],
        }
    return {
        "pilot_shard_hours": pilot_shard_hours,
        "pilot_summed_unit_hours": round(summed / 3600.0, 4),
        "wall_factor": round(wall_factor, 6),
        "pilot_wall_s_per_unit": round(pilot_shard_hours * 3600.0 / len(rows), 3),
        "heldout_by_source": dict(sorted(heldout_by_source.items())),
        "samples": samples,
        "fixed_hours": round(fixed_hours, 4),
        "compute_units_per_hour": list(COMPUTE_UNITS_PER_HOUR),
        "conditions": per_condition,
        "sets": set_items,
    }


def _fixed_hours(gpu_time: Mapping[str, Any], heldout_tasks: int) -> float:
    """Per-session overhead from the r3 timed steps; smoothing scaled to the held-out wishes."""
    seconds = 0.0
    smoothed_records = 600
    for step in gpu_time.get("steps", []):
        name = str(step.get("step", ""))
        if name in {"vllm_install", "vllm_start", "smoke"}:
            seconds += float(step.get("seconds", 0.0))
        elif name == "smoothing":
            seconds += float(step.get("seconds", 0.0)) * heldout_tasks / smoothed_records
    return seconds / 3600.0


def build_plan(
    results_path: Path = DEFAULT_RESULTS,
    gpu_time_path: Path = DEFAULT_GPU_TIME,
    levels_stats_path: Path = DEFAULT_LEVELS_STATS,
    *,
    simulations: int = SIMULATIONS,
    resamples: int = RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Build the precision and compute plan from the committed pilot artifacts."""
    task_means, sample_counts = load_task_means(Path(results_path))
    samples = sorted({n for per_task in sample_counts.values() for n in per_task.values()})
    stats = json.loads(Path(levels_stats_path).read_text(encoding="utf-8"))
    heldout_by_source = {
        str(source): int(count)
        for source, count in stats["splits"]["split_by_source"]["heldout"].items()
    }
    heldout_tasks = sum(heldout_by_source.values())
    if heldout_tasks != HELDOUT_TASKS:
        raise ValueError(f"{levels_stats_path}: {heldout_tasks} held-out tasks, expected 300")
    gpu_time = json.loads(Path(gpu_time_path).read_text(encoding="utf-8"))

    secondary = [pair for pair in CONTRASTS if pair not in PRIMARY_CONTRASTS]
    ordered = list(PRIMARY_CONTRASTS) + secondary
    pilot_tasks = len(next(iter(task_means.values())))
    pilot_indices = bootstrap_indices(pilot_tasks, resamples, seed)
    contrasts = []
    for a, b in ordered:
        name = f"{a}-{b}"
        differences = paired_differences(task_means, a, b)
        low, high = paired_interval(differences, pilot_indices)
        plan = plan_contrast(
            differences,
            tasks=heldout_tasks,
            simulations=simulations,
            resamples=resamples,
            seed=contrast_seed(seed, name),
            family_size=len(PRIMARY_CONTRASTS),
        )
        contrasts.append(
            {
                "name": name,
                "primary": (a, b) in PRIMARY_CONTRASTS,
                "pilot_half_width": round((high - low) / 2.0, 6),
                **plan,
            }
        )

    return {
        "format_version": 1,
        "inputs": {
            "results": str(results_path),
            "results_sha256": sha256_file(Path(results_path)),
            "gpu_time": str(gpu_time_path),
            "gpu_time_sha256": sha256_file(Path(gpu_time_path)),
            "levels_stats": str(levels_stats_path),
            "levels_stats_sha256": sha256_file(Path(levels_stats_path)),
        },
        "pilot_tasks": pilot_tasks,
        "pilot_samples_per_task": samples,
        "heldout_tasks": heldout_tasks,
        "primary_family": [f"{a}-{b}" for a, b in PRIMARY_CONTRASTS],
        "settings": {
            "simulations": simulations,
            "resamples": resamples,
            "seed": seed,
            "alpha": ALPHA,
            "power": POWER,
            "delta_grid_step": 0.001,
            "interval": "percentile, paired task-level, shared index matrix",
        },
        "assumptions": [
            (
                "The 300 held-out tasks' paired task-level differences are distributed like "
                "the 100 pilot tasks' differences (pilot 54/12/34 vs held-out 154/43/103 "
                "BigCodeBench/HumanEval+/MBPP+), so 300 tasks are drawn with replacement "
                "from the 100 pilot differences."
            ),
            "Three samples per (condition, task), as in the pilot.",
            (
                "Power shifts the centred pilot differences to the true effect; the spread "
                "of the differences does not change with the effect size."
            ),
            (
                "holm_worst_case uses alpha/4, the level Holm applies to the smallest "
                "p-value of the four primary contrasts; the other ranks are tested at "
                "alpha/3, alpha/2 and alpha."
            ),
            (
                "Compute assumes the r3 serving setup (A100-40GB, Qwen3-8B-AWQ on vLLM, two "
                "workers) and the r3 per-(condition, source) unit times; the held-out "
                "wishes are smoothed on the GPU first (the fixed overhead)."
            ),
        ],
        "contrasts": contrasts,
        "compute": compute_estimate(
            Path(results_path),
            pilot_shard_hours=float(gpu_time["pilot_shard_hours"]),
            heldout_by_source=heldout_by_source,
            samples=samples[0] if len(samples) == 1 else SAMPLES,
            fixed_hours=_fixed_hours(gpu_time, heldout_tasks),
        ),
    }


def _pp(value: float | None, *, sign: bool = False) -> str:
    if value is None:
        return "> 40"
    return f"{value * 100:+.1f}" if sign else f"{value * 100:.1f}"


def render_markdown(plan: Mapping[str, Any]) -> str:
    """Render the plan as a short Markdown report."""
    settings = plan["settings"]
    lines = [
        "# Held-out precision and compute plan (from the r3 pilot)",
        "",
        (
            f"Planning approximation from `{plan['inputs']['results']}` "
            f"(sha256 `{plan['inputs']['results_sha256']}`): {plan['pilot_tasks']} pilot "
            f"tasks resampled to {plan['heldout_tasks']} held-out tasks, "
            f"{settings['simulations']} simulated evaluations per contrast, each with the "
            f"paper's paired percentile bootstrap ({settings['resamples']} resamples, seed "
            f"{settings['seed']}). Not a held-out result."
        ),
        "",
        (
            "Minimum detectable effect (MDE): the smallest true difference whose 95% "
            "interval excludes 0 in at least 80% of simulations. The Holm column uses "
            f"alpha/{len(plan['primary_family'])}, the worst case for a primary contrast."
        ),
        "",
        (
            "| contrast | primary | pilot diff (pp) | pilot half-width, n=100 | expected "
            "half-width, n=300 [p10, p90] | MDE 80% (pp) | MDE 80%, Holm worst case (pp) "
            "| normal approx. half-width / MDE |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in plan["contrasts"]:
        half = item["half_width"]
        normal = item["normal"]
        lines.append(
            f"| {item['name']} | {'yes' if item['primary'] else 'no'} | "
            f"{_pp(item['pilot_mean'], sign=True)} | {_pp(item['pilot_half_width'])} | "
            f"{_pp(half['median'])} [{_pp(half['p10'])}, {_pp(half['p90'])}] | "
            f"{_pp(item['mde']['alpha_0.05'])} | {_pp(item['mde']['holm_worst_case'])} | "
            f"{_pp(normal['half_width'])} / {_pp(normal['mde']['alpha_0.05'])} |"
        )

    compute = plan["compute"]
    lines.extend(
        [
            "",
            "## Compute (A100-40GB, r3 serving setup)",
            "",
            (
                f"r3 pilot: {compute['pilot_shard_hours']} shard-hours for "
                f"{plan['pilot_tasks'] * 9 * plan['pilot_samples_per_task'][0]} units "
                f"({compute['pilot_wall_s_per_unit']} s of GPU wall time per unit; summed unit "
                f"time {compute['pilot_summed_unit_hours']} h at two workers, wall factor "
                f"{compute['wall_factor']}). Unit time is averaged per (condition, source) "
                f"and scaled to the held-out mix {compute['heldout_by_source']} at "
                f"{compute['samples']} samples. Fixed overhead per session (vLLM install and "
                f"start, smoke, held-out smoothing): {compute['fixed_hours']} h."
            ),
            "",
            "| condition | pilot s/unit (summed) | pilot tokens/unit | held-out shard-hours |",
            "| --- | --- | --- | --- |",
        ]
    )
    for condition, item in compute["conditions"].items():
        lines.append(
            f"| {condition} | {item['pilot_mean_unit_s']} | {item['pilot_mean_tokens']:.0f} | "
            f"{item['shard_hours']} |"
        )
    low_rate, high_rate = compute["compute_units_per_hour"]
    lines.extend(
        [
            "",
            (
                f"| set | units | shard-hours | total GPU-hours | compute units "
                f"({low_rate:g}-{high_rate:g}/h) |"
            ),
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for name, item in compute["sets"].items():
        units_low, units_high = item["compute_units"]
        lines.append(
            f"| {name} ({', '.join(item['conditions'])}) | {item['units']} | "
            f"{item['shard_hours']} | {item['total_gpu_hours']} | {units_low}-{units_high} |"
        )
    lines.extend(["", "## Assumptions", "", *[f"- {text}" for text in plan["assumptions"]], ""])
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Write ``heldout_power.json`` and ``heldout_power.md`` (CLI entry)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--gpu-time", type=Path, default=DEFAULT_GPU_TIME)
    parser.add_argument("--levels-stats", type=Path, default=DEFAULT_LEVELS_STATS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--simulations", type=int, default=SIMULATIONS)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args(argv)
    plan = build_plan(
        args.results,
        args.gpu_time,
        args.levels_stats,
        simulations=args.simulations,
        resamples=args.resamples,
        seed=args.seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / f"{OUTPUT_STEM}.json"
    md_path = args.output_dir / f"{OUTPUT_STEM}.md"
    json_path.write_text(dumps_deterministic(plan), encoding="utf-8")
    md_path.write_text(render_markdown(plan), encoding="utf-8")
    print(render_markdown(plan))
    print(f"wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ALL_CONDITIONS",
    "HELDOUT_TASKS",
    "PRIMARY_CONDITIONS",
    "PRIMARY_CONTRASTS",
    "build_plan",
    "compute_estimate",
    "contrast_seed",
    "load_task_means",
    "main",
    "paired_differences",
    "plan_contrast",
    "render_markdown",
    "sha256_file",
]
