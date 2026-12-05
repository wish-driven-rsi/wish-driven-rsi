"""Tests for the exploratory r5 model-swap comparison (r5 vs r3 on the same pilot tasks).

The fixtures are small synthetic ``results.jsonl`` and ``manifest.json`` pairs: a baseline
run (standing in for r3, with extra conditions and tasks) and a swapped-model run (standing in
for r5) on a subset of its tasks.  The checks cover the paired task set, the shared bootstrap
indices, the per-condition model difference, the contrast change, and the refusal of
comparisons whose held-fixed inputs (seed, smoothing, detector, levels) differ.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from wishrec.analysis import model_swap as ms
from wishrec.harness.bootstrap import BOOTSTRAP_SEED, bootstrap_indices, paired_interval

ALL_CONDITIONS = ("B1", "H0", "H1", "H2", "H3", "H4", "B2", "B3", "DISCARD")


def _write_results(
    path: Path,
    rates: dict[str, list[float]],
    *,
    samples: int = 3,
    prefix: str = "pilot",
    sample_indices: Sequence[int] | None = None,
) -> Path:
    """Write a results.jsonl where task ``t`` passes ``round(rate * samples)`` samples.

    ``sample_indices`` keeps only those sample indices (a run stopped after some shards).
    """
    keep = set(range(samples)) if sample_indices is None else set(sample_indices)
    rows = [
        {
            "condition": condition,
            "task_key": f"{prefix}/{index:03d}",
            "sample_index": sample,
            "pass": sample < round(rate * samples),
            "pass_at_1": sample < round(rate * samples),
        }
        for condition, per_task in rates.items()
        for index, rate in enumerate(per_task)
        for sample in range(samples)
        if sample in keep
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def _config(model: str, tasks: int, conditions: list[str], **overrides: object) -> dict:
    """A run config with the fields the swap check reads."""
    config: dict = {
        "run_id": "run",
        "task_keys": [f"pilot/{index:03d}" for index in range(tasks)],
        "conditions": conditions,
        "sample_indices": [0, 1, 2],
        "seed": 20261121,
        "turn_cap": 12,
        "question_budget": 5,
        "generator": {"model": model, "temperature": 0.7, "top_p": 0.95, "tool_mode": "text"},
        "frontier": {"model": model},
        "harness_source_hash": f"hash-{model}",
        "levels_tasks_sha256": "levels-sha",
        "smoothing": {"sha256": "smoothing-sha", "model": "Qwen/Qwen3-8B-AWQ", "records": 600},
        "detector": {"path": "results/detector-smoothed-v2/model.json", "sha256": "det-sha"},
    }
    config.update(overrides)
    return config


def _write_manifest(run_dir: Path, config: dict) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "manifest.json"
    config = dict(config, run_id=run_dir.name)
    path.write_text(json.dumps({"run_id": run_dir.name, "config": config}), encoding="utf-8")
    return path


def _baseline_rates(n: int) -> dict[str, list[float]]:
    """r3 stand-in: B1 passes everything, H0 alternates, the rest sit in between."""
    h0 = [float(index % 2) for index in range(n)]
    rates = {name: list(h0) for name in ALL_CONDITIONS}
    rates["B1"] = [1.0] * n
    rates["H3"] = [1.0 if index % 4 == 0 else h0[index] for index in range(n)]
    return rates


def _swap_rates(n: int) -> dict[str, list[float]]:
    """r5 stand-in: every condition gains one third on each task over the baseline H0."""
    base = _baseline_rates(n)
    return {
        name: [min(1.0, value + 1.0 / 3.0) for value in base[name]] for name in ms.SWAP_CONDITIONS
    }


def _fixture(tmp_path: Path, *, run_tasks: int = 20, baseline_tasks: int = 40, **overrides):
    baseline_dir = tmp_path / "r3-pilot"
    run_dir = tmp_path / "r5-qwen14b"
    baseline = _write_results(baseline_dir / "results.jsonl", _baseline_rates(baseline_tasks))
    run = _write_results(run_dir / "results.jsonl", _swap_rates(run_tasks))
    _write_manifest(
        baseline_dir, _config("Qwen/Qwen3-8B-AWQ", baseline_tasks, list(ALL_CONDITIONS))
    )
    _write_manifest(
        run_dir,
        _config("Qwen/Qwen3-14B-AWQ", run_tasks, list(ms.SWAP_CONDITIONS), **overrides),
    )
    return run, baseline


def test_swap_design_is_the_r4_primary_family_on_five_conditions():
    assert ms.SWAP_CONDITIONS == ("B1", "H0", "H2", "H3", "DISCARD")
    assert ms.SWAP_CONTRASTS == (("B1", "H0"), ("H2", "H0"), ("H3", "H0"), ("H3", "DISCARD"))


def test_pairs_on_the_run_tasks_and_reports_both_models(tmp_path):
    run, baseline = _fixture(tmp_path)
    analysis = ms.analyse(run, baseline, resamples=200)
    assert analysis["tasks"] == 20
    assert analysis["baseline"]["tasks_available"] == 40
    assert analysis["run"]["model"] == "Qwen/Qwen3-14B-AWQ"
    assert analysis["baseline"]["model"] == "Qwen/Qwen3-8B-AWQ"
    assert analysis["sample_indices"] == [0, 1, 2]
    assert analysis["run"]["samples"] == 3
    assert analysis["baseline"]["samples"] == 3
    assert analysis["exploratory"] is True
    assert set(analysis["pass_at_1"]) == set(ms.SWAP_CONDITIONS)


def test_per_condition_model_difference_is_paired_by_task(tmp_path):
    run, baseline = _fixture(tmp_path)
    analysis = ms.analyse(run, baseline, resamples=500)
    h0 = analysis["pass_at_1"]["H0"]
    # H0 alternates 0/1 on the baseline; the swap adds 1/3 where it was 0.
    assert h0["baseline"] == pytest.approx(0.5)
    assert h0["run"] == pytest.approx(0.5 + 0.5 / 3.0, abs=1e-6)
    assert h0["difference"] == pytest.approx(h0["run"] - h0["baseline"], abs=1e-6)
    differences = np.array([1.0 / 3.0 if index % 2 == 0 else 0.0 for index in range(20)])
    low, high = paired_interval(differences, bootstrap_indices(20, 500, BOOTSTRAP_SEED))
    assert h0["ci_low"] == pytest.approx(low, abs=1e-6)
    assert h0["ci_high"] == pytest.approx(high, abs=1e-6)
    assert h0["excludes_zero"] is True
    b1 = analysis["pass_at_1"]["B1"]
    assert b1["difference"] == pytest.approx(0.0)
    assert b1["excludes_zero"] is False


def test_contrasts_are_reported_per_run_with_their_change(tmp_path):
    run, baseline = _fixture(tmp_path)
    analysis = ms.analyse(run, baseline, resamples=300)
    names = [item["name"] for item in analysis["contrasts"]]
    assert names == ["B1-H0", "H2-H0", "H3-H0", "H3-DISCARD"]
    gap = analysis["contrasts"][0]
    assert gap["baseline"]["difference"] == pytest.approx(0.5)
    assert gap["run"]["difference"] == pytest.approx(1.0 - (0.5 + 0.5 / 3.0), abs=1e-6)
    assert gap["change"]["difference"] == pytest.approx(
        gap["run"]["difference"] - gap["baseline"]["difference"], abs=1e-6
    )
    for item in analysis["contrasts"]:
        for side in ("run", "baseline", "change"):
            assert item[side]["ci_low"] <= item[side]["difference"] <= item[side]["ci_high"]


def test_held_fixed_inputs_are_checked_and_recorded(tmp_path):
    run, baseline = _fixture(tmp_path)
    analysis = ms.analyse(run, baseline, resamples=100)
    held = analysis["held_fixed"]
    for field in ("seed", "sample_indices", "levels_tasks_sha256", "smoothing", "detector"):
        assert held[field]["equal"] is True, field
    assert held["task_keys"]["run_subset_of_baseline"] is True
    assert analysis["changed"]["generator_model"] == {
        "run": "Qwen/Qwen3-14B-AWQ",
        "baseline": "Qwen/Qwen3-8B-AWQ",
    }
    assert analysis["changed"]["harness_source_hash_equal"] is False


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seed", 20261204),
        ("smoothing", {"sha256": "other", "model": "Qwen/Qwen3-14B-AWQ", "records": 600}),
        ("detector", {"path": "results/detector-smoothed-v2/model.json", "sha256": "refit"}),
        ("levels_tasks_sha256", "v1-levels"),
        ("sample_indices", [0]),
        (
            "generator",
            {"model": "Qwen/Qwen3-14B-AWQ", "temperature": 0.6, "top_p": 0.95, "tool_mode": "text"},
        ),
        (
            "generator",
            {"model": "Qwen/Qwen3-14B-AWQ", "temperature": 0.7, "top_p": 0.8, "tool_mode": "text"},
        ),
        (
            "generator",
            {
                "model": "Qwen/Qwen3-14B-AWQ",
                "temperature": 0.7,
                "top_p": 0.95,
                "tool_mode": "native",
            },
        ),
        (
            "generator",
            {
                "model": "Qwen/Qwen3-14B-AWQ",
                "temperature": 0.7,
                "top_p": 0.95,
                "tool_mode": "text",
                "enable_thinking": True,
            },
        ),
        (
            "generator",
            {
                "model": "Qwen/Qwen3-14B-AWQ",
                "temperature": 0.7,
                "top_p": 0.95,
                "tool_mode": "text",
                "max_tokens": 4096,
            },
        ),
    ],
)
def test_a_changed_held_fixed_input_is_refused(tmp_path, field, value):
    run, baseline = _fixture(tmp_path, **{field: value})
    with pytest.raises(ValueError, match=field):
        ms.analyse(run, baseline, resamples=50)


def test_run_tasks_outside_the_baseline_are_refused(tmp_path):
    run, baseline = _fixture(tmp_path, run_tasks=20, baseline_tasks=10)
    with pytest.raises(ValueError, match="baseline"):
        ms.analyse(run, baseline, resamples=50, check_manifests=False)


def test_expected_tasks_is_enforced(tmp_path):
    run, baseline = _fixture(tmp_path)
    with pytest.raises(ValueError, match="expected 100 tasks"):
        ms.analyse(run, baseline, expected_tasks=100, resamples=50)


def test_missing_condition_is_refused(tmp_path):
    run, baseline = _fixture(tmp_path)
    rows = [
        line
        for line in run.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["condition"] != "DISCARD"
    ]
    run.write_text("\n".join(rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="DISCARD"):
        ms.analyse(run, baseline, resamples=50)


def test_only_model_and_endpoint_address_may_differ_in_the_generator(tmp_path):
    generator = {
        "model": "Qwen/Qwen3-14B-AWQ",
        "base_url": "http://127.0.0.1:8001/v1",
        "temperature": 0.7,
        "top_p": 0.95,
        "tool_mode": "text",
    }
    run, baseline = _fixture(tmp_path, generator=generator)
    analysis = ms.analyse(run, baseline, resamples=50)
    held = analysis["held_fixed"]["generator_settings"]
    assert held["equal"] is True
    assert held["run"] == {"temperature": 0.7, "top_p": 0.95, "tool_mode": "text"}


def test_a_missing_generator_block_is_refused(tmp_path):
    run, baseline = _fixture(tmp_path, generator=None)
    with pytest.raises(ValueError, match="generator"):
        ms.analyse(run, baseline, resamples=50)


def _restrict(path: Path, indices: set[int]) -> list[dict]:
    """The rows of ``path`` whose sample index is in ``indices``."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [row for row in rows if row["sample_index"] in indices]


@pytest.mark.parametrize("completed", [[0, 1, 2], [0], [0, 1], [1]])
def test_completed_sample_shards_are_compared_on_the_same_indices(tmp_path, completed):
    """A run stopped after k sample-index shards is compared with r3 on those indices only."""
    run, baseline = _fixture(tmp_path)
    _write_results(run, _swap_rates(20), sample_indices=completed)
    analysis = ms.analyse(run, baseline, resamples=200)
    assert analysis["sample_indices"] == completed
    assert analysis["run"]["samples"] == len(completed)
    assert analysis["baseline"]["samples"] == len(completed)

    # Reference: task means of both runs restricted to the same sample indices.
    def task_means(path: Path, condition: str) -> np.ndarray:
        per_task: dict[str, list[float]] = {}
        for row in _restrict(path, set(completed)):
            if row["condition"] == condition and row["task_key"] < "pilot/020":
                per_task.setdefault(row["task_key"], []).append(float(row["pass_at_1"]))
        return np.array([np.mean(per_task[key]) for key in sorted(per_task)])

    for name in ms.SWAP_CONDITIONS:
        run_vector, base_vector = task_means(run, name), task_means(baseline, name)
        item = analysis["pass_at_1"][name]
        assert item["run"] == pytest.approx(run_vector.mean(), abs=1e-6), name
        assert item["baseline"] == pytest.approx(base_vector.mean(), abs=1e-6), name
        low, high = paired_interval(
            run_vector - base_vector, bootstrap_indices(20, 200, BOOTSTRAP_SEED)
        )
        assert item["ci_low"] == pytest.approx(low, abs=1e-6), name
        assert item["ci_high"] == pytest.approx(high, abs=1e-6), name
    markdown = ms.render_markdown(analysis)
    assert f"sample indices {completed}" in markdown


def test_uneven_sample_coverage_in_the_run_is_refused(tmp_path):
    run, baseline = _fixture(tmp_path)
    _write_results(run, _swap_rates(20), sample_indices=[0, 1])
    rows = [json.loads(line) for line in run.read_text(encoding="utf-8").splitlines()]
    # One task of one condition lost its second sample: a partial shard.
    rows = [
        row
        for row in rows
        if not (row["condition"] == "H3" and row["task_key"] == "pilot/007" and row["sample_index"])
    ]
    run.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="uneven sample"):
        ms.analyse(run, baseline, resamples=50)


def test_a_planned_task_with_no_stored_result_is_refused(tmp_path):
    """A task whose every unit errored is absent from results.jsonl but was planned."""
    run, baseline = _fixture(tmp_path)
    rows = [json.loads(line) for line in run.read_text(encoding="utf-8").splitlines()]
    rows = [row for row in rows if row["task_key"] != "pilot/005"]
    run.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"planned.*pilot/005"):
        ms.analyse(run, baseline, resamples=50)


def test_a_condition_missing_tasks_in_the_run_is_refused(tmp_path):
    run, baseline = _fixture(tmp_path)
    rows = [json.loads(line) for line in run.read_text(encoding="utf-8").splitlines()]
    rows = [
        row for row in rows if not (row["condition"] == "H2" and row["task_key"] == "pilot/003")
    ]
    run.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="H2"):
        ms.analyse(run, baseline, resamples=50)


def test_baseline_lacking_a_completed_sample_index_is_refused(tmp_path):
    run, baseline = _fixture(tmp_path)
    _write_results(baseline, _baseline_rates(40), sample_indices=[0, 1])
    _write_results(run, _swap_rates(20), sample_indices=[2])
    with pytest.raises(ValueError, match="sample"):
        ms.analyse(run, baseline, resamples=50, check_manifests=False)


def test_run_sample_indices_outside_the_manifest_are_refused(tmp_path):
    run, baseline = _fixture(tmp_path)
    _write_results(run, _swap_rates(20), samples=4, sample_indices=[3])
    _write_results(baseline, _baseline_rates(40), samples=4)
    with pytest.raises(ValueError, match="sample"):
        ms.analyse(run, baseline, resamples=50)


@pytest.mark.parametrize(("alpha", "label"), [(0.05, "95%"), (0.10, "90%"), (0.01, "99%")])
def test_interval_labels_follow_alpha(tmp_path, alpha, label):
    run, baseline = _fixture(tmp_path)
    analysis = ms.analyse(run, baseline, resamples=50, alpha=alpha)
    markdown = ms.render_markdown(analysis)
    assert f"{label} percentile intervals" in markdown
    assert f"{label} CI (pp)" in markdown
    others = {"95%", "90%", "99%"} - {label}
    for other in others:
        assert other not in markdown, other


def test_missing_manifest_is_refused_unless_the_check_is_disabled(tmp_path):
    run, baseline = _fixture(tmp_path)
    (run.parent / "manifest.json").unlink()
    with pytest.raises(ValueError, match="manifest"):
        ms.analyse(run, baseline, resamples=50)
    analysis = ms.analyse(run, baseline, resamples=50, check_manifests=False)
    assert analysis["held_fixed"] is None
    assert analysis["run"]["model"] is None


def test_main_writes_deterministic_json_and_markdown(tmp_path):
    run, baseline = _fixture(tmp_path)
    out = tmp_path / "analysis-r5"
    argv = [str(run), "--baseline", str(baseline), "--output-dir", str(out), "--resamples", "200"]
    assert ms.main(argv) == 0
    first = (out / "model_swap.json").read_bytes()
    markdown = (out / "model_swap.md").read_text(encoding="utf-8")
    assert ms.main(argv) == 0
    assert (out / "model_swap.json").read_bytes() == first
    for marker in (
        "Exploratory",
        "not preregistered",
        "Qwen/Qwen3-14B-AWQ",
        "H3-DISCARD",
        "r5-qwen14b minus r3-pilot",
    ):
        assert marker in markdown, marker
    payload = json.loads(first)
    assert payload["bootstrap"]["resamples"] == 200
    assert payload["tasks"] == 20
