"""Tests for the held-out precision and compute plan built from the r3 pilot."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from wishrec.analysis import heldout_power as hp

R3_RESULTS = Path("results/runs/r3-pilot/results.jsonl")
R3_GPU_TIME = Path("results/runs/r3-pilot/gpu_time.json")
V2_STATS = Path("results/levels-v2/stats.json")
COMMITTED = Path("results/analysis-r3/heldout_power.json")


def test_expected_half_width_shrinks_like_root_n_and_matches_the_normal_formula():
    rng = np.random.default_rng(3)
    differences = rng.choice([-1.0, -1 / 3, 0.0, 0.0, 1 / 3, 2 / 3, 1.0], size=100)
    sd = float(differences.std(ddof=1))
    at_100 = hp.plan_contrast(differences, tasks=100, simulations=120, seed=1)
    at_300 = hp.plan_contrast(differences, tasks=300, simulations=120, seed=1)
    assert at_300["half_width"]["median"] < at_100["half_width"]["median"]
    ratio = at_100["half_width"]["median"] / at_300["half_width"]["median"]
    assert ratio == pytest.approx(math.sqrt(3), rel=0.1)
    assert at_300["half_width"]["median"] == pytest.approx(1.96 * sd / math.sqrt(300), rel=0.1)
    assert at_300["normal"]["half_width"] == pytest.approx(1.96 * sd / math.sqrt(300), rel=1e-3)


def test_mde_is_near_the_normal_approximation_and_grows_under_holm():
    rng = np.random.default_rng(5)
    differences = rng.choice([-2 / 3, -1 / 3, 0.0, 0.0, 0.0, 1 / 3, 2 / 3], size=100)
    sd = float(differences.std(ddof=1))
    plan = hp.plan_contrast(differences, tasks=300, simulations=200, seed=2, family_size=4)
    expected = (1.959964 + 0.841621) * sd / math.sqrt(300)
    assert plan["mde"]["alpha_0.05"] == pytest.approx(expected, rel=0.15)
    assert plan["normal"]["mde"]["alpha_0.05"] == pytest.approx(expected, rel=1e-3)
    assert plan["mde"]["holm_worst_case"] > plan["mde"]["alpha_0.05"]


def test_power_curve_is_monotone_in_the_true_effect():
    differences = np.array([0.0, 1 / 3, -1 / 3, 2 / 3, 0.0, -2 / 3, 1.0, 0.0] * 12)
    plan = hp.plan_contrast(differences, tasks=300, simulations=100, seed=4)
    curve = [point["power"] for point in plan["power_curve"]]
    assert curve == sorted(curve)
    assert curve[0] <= 0.1  # at no effect the interval excludes 0 about alpha of the time


def test_plan_contrast_rejects_empty_differences():
    with pytest.raises(ValueError, match="non-empty"):
        hp.plan_contrast(np.array([]), tasks=300)


def _write_results(tmp_path: Path) -> Path:
    rows = [
        {
            "condition": condition,
            "task_key": task,
            "sample_index": sample,
            "pass_at_1": condition == "B1",
            "duration_s": duration * (3.0 if task.startswith("bigcode") else 1.0),
            "totals": {"total_tokens": 100},
        }
        for condition, duration in (("B1", 2.0), ("H0", 1.0), ("B3", 0.5))
        for task in ("humanevalplus/1", "mbppplus/2", "bigcodebench/3")
        for sample in range(2)
    ]
    path = tmp_path / "results.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_compute_estimate_scales_unit_time_to_the_heldout_mix(tmp_path):
    results = _write_results(tmp_path)
    # 3 conditions x 3 tasks x 2 samples; summed unit time = 2*(2+2+6) + 2*(1+1+3) + 2*(.5+.5+1.5)
    summed = 2 * 10 + 2 * 5 + 2 * 2.5
    estimate = hp.compute_estimate(
        results,
        pilot_shard_hours=summed / 3600 / 2,  # two concurrent workers
        heldout_by_source={"humanevalplus": 1, "mbppplus": 1, "bigcodebench": 1},
        samples=2,
        condition_sets={"two": ("B1", "H0"), "all": ("B1", "H0", "B3")},
        fixed_hours=0.0,
    )
    assert estimate["wall_factor"] == pytest.approx(0.5)
    assert estimate["sets"]["all"]["shard_hours"] == pytest.approx(summed / 3600 / 2, abs=1e-4)
    assert estimate["sets"]["two"]["shard_hours"] == pytest.approx(30 / 3600 / 2, abs=1e-4)
    assert estimate["sets"]["two"]["units"] == 12


@pytest.mark.parametrize("bad", ["NaN", "inf", float("nan"), float("inf")])
def test_compute_estimate_rejects_non_finite_durations(tmp_path, bad):
    path = tmp_path / "results.jsonl"
    row = {"condition": "B1", "task_key": "mbppplus/1", "duration_s": bad, "totals": {}}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        hp.compute_estimate(path, pilot_shard_hours=1.0, heldout_by_source={"mbppplus": 1})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, 0.0])
def test_compute_estimate_rejects_bad_pilot_shard_hours(tmp_path, bad):
    results = _write_results(tmp_path)
    with pytest.raises(ValueError, match="pilot_shard_hours"):
        hp.compute_estimate(results, pilot_shard_hours=bad, heldout_by_source={"mbppplus": 1})


def test_main_writes_json_and_markdown(tmp_path):
    out = tmp_path / "out"
    code = hp.main(
        [
            "--results",
            str(R3_RESULTS),
            "--gpu-time",
            str(R3_GPU_TIME),
            "--levels-stats",
            str(V2_STATS),
            "--output-dir",
            str(out),
            "--simulations",
            "20",
            "--resamples",
            "200",
        ]
    )
    assert code == 0
    payload = json.loads((out / "heldout_power.json").read_text(encoding="utf-8"))
    names = [item["name"] for item in payload["contrasts"]]
    assert names[:4] == ["B1-H0", "H3-H0", "H2-H0", "H3-DISCARD"]
    assert payload["assumptions"]
    markdown = (out / "heldout_power.md").read_text(encoding="utf-8")
    assert "B1-H0" in markdown
    assert "minimum detectable" in markdown.lower()


def test_committed_plan_matches_the_committed_pilot():
    payload = json.loads(COMMITTED.read_text(encoding="utf-8"))
    assert payload["inputs"]["results_sha256"] == hp.sha256_file(R3_RESULTS)
    assert payload["inputs"]["gpu_time_sha256"] == hp.sha256_file(
        Path(payload["inputs"]["gpu_time"])
    )
    assert payload["inputs"]["levels_stats_sha256"] == hp.sha256_file(
        Path(payload["inputs"]["levels_stats"])
    )
    assert payload["heldout_tasks"] == 300
    first = payload["contrasts"][0]
    assert first["name"] == "B1-H0"
    task_means, _ = hp.load_task_means(R3_RESULTS)
    differences = hp.paired_differences(task_means, "B1", "H0")
    plan = hp.plan_contrast(
        differences,
        tasks=payload["heldout_tasks"],
        simulations=payload["settings"]["simulations"],
        resamples=payload["settings"]["resamples"],
        seed=hp.contrast_seed(payload["settings"]["seed"], "B1-H0"),
        family_size=len(payload["primary_family"]),
    )
    assert plan["half_width"]["median"] == pytest.approx(first["half_width"]["median"], abs=1e-6)
    assert plan["mde"] == pytest.approx(first["mde"], abs=1e-6)
