"""Tests for the preregistered held-out confirmatory analysis (Holm over the primary family)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from wishrec.analysis import heldout_confirmatory as hc

PREREG = Path("docs/preregistration-heldout.md")


def _write(tmp_path: Path, rates: dict[str, list[float]], *, samples: int = 3) -> Path:
    """Write a results.jsonl where task ``t`` passes ``round(rate * samples)`` samples."""
    rows = []
    for condition, per_task in rates.items():
        for index, rate in enumerate(per_task):
            passes = round(rate * samples)
            rows.extend(
                {
                    "condition": condition,
                    "task_key": f"heldout/{index:03d}",
                    "sample_index": sample,
                    "pass_at_1": sample < passes,
                    "pass": sample < passes,
                }
                for sample in range(samples)
            )
    path = tmp_path / "results.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def _rates(n: int, *, b1: float, h3: float, h2: float, discard: float) -> dict[str, list[float]]:
    """Per-task rates: H0 alternates 0/1; others pass on an extra share of tasks."""
    h0 = [float(index % 2) for index in range(n)]

    def lifted(share: float) -> list[float]:
        cutoff = round(share * n)
        return [1.0 if (index % 2 == 0 and index < 2 * cutoff) else h0[index] for index in range(n)]

    return {
        "B1": lifted(b1),
        "H0": h0,
        "H2": lifted(h2),
        "H3": lifted(h3),
        "DISCARD": lifted(discard),
    }


def test_holm_adjusts_in_step_down_order():
    adjusted = hc.holm_adjust([0.01, 0.04, 0.03, 0.20])
    assert adjusted == pytest.approx([0.04, 0.09, 0.09, 0.20])


def test_bootstrap_p_value_is_small_when_every_resample_is_positive_and_one_at_zero():
    assert hc.bootstrap_p_value([0.1, 0.2, 0.3]) == pytest.approx(0.0)
    assert hc.bootstrap_p_value([-0.1, 0.1]) == pytest.approx(1.0)


def test_large_gap_is_confirmed_and_null_contrasts_are_not(tmp_path):
    results = _write(tmp_path, _rates(300, b1=0.3, h3=0.0, h2=0.0, discard=0.0))
    analysis = hc.analyse(results, expected_tasks=300, expected_samples=3)
    by_name = {item["name"]: item for item in analysis["primary"]}
    assert by_name["B1-H0"]["decision"] == "confirmed"
    assert by_name["H3-H0"]["decision"] == "not confirmed"
    assert by_name["H3-DISCARD"]["decision"] == "not confirmed"
    assert analysis["claims"]["gap_established"] is True
    assert analysis["claims"]["clarification_recovers"] is False


def test_reversed_direction_is_reported_as_reversed(tmp_path):
    rates = _rates(300, b1=0.3, h3=0.0, h2=0.0, discard=0.3)
    analysis = hc.analyse(_write(tmp_path, rates), expected_tasks=300, expected_samples=3)
    by_name = {item["name"]: item for item in analysis["primary"]}
    assert by_name["H3-DISCARD"]["decision"] == "reversed"


def test_incomplete_results_are_refused(tmp_path):
    rates = _rates(10, b1=0.3, h3=0.0, h2=0.0, discard=0.0)
    with pytest.raises(ValueError, match="expected 300 tasks"):
        hc.analyse(_write(tmp_path, rates), expected_tasks=300, expected_samples=3)


def test_missing_primary_condition_is_refused(tmp_path):
    rates = _rates(300, b1=0.3, h3=0.0, h2=0.0, discard=0.0)
    del rates["DISCARD"]
    with pytest.raises(ValueError, match="DISCARD"):
        hc.analyse(_write(tmp_path, rates), expected_tasks=300, expected_samples=3)


def _levels(tmp_path: Path, n: int = 300, *, extra_pilot: int = 2) -> Path:
    """A levels tasks.jsonl whose held-out split is ``heldout/000`` .. ``heldout/<n-1>``."""
    records = [{"key": f"heldout/{index:03d}", "split": "heldout"} for index in range(n)]
    records += [{"key": f"pilot/{index:03d}", "split": "pilot"} for index in range(extra_pilot)]
    path = tmp_path / "tasks.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    return path


def test_heldout_task_keys_reads_only_the_heldout_split(tmp_path):
    keys = hc.heldout_task_keys(_levels(tmp_path, 5))
    assert keys == frozenset(f"heldout/{index:03d}" for index in range(5))


def test_a_non_heldout_task_is_refused_even_at_the_right_count(tmp_path):
    results = _write(tmp_path, _rates(300, b1=0.3, h3=0.1, h2=0.0, discard=0.0))
    rows = results.read_text(encoding="utf-8").replace('"heldout/299"', '"pilot/000"')
    results.write_text(rows, encoding="utf-8")
    expected = hc.heldout_task_keys(_levels(tmp_path))
    with pytest.raises(ValueError, match="held-out split"):
        hc.analyse(results, expected_task_keys=expected, expected_tasks=300, expected_samples=3)


def test_conditions_with_different_task_sets_are_refused(tmp_path):
    rates = _rates(300, b1=0.3, h3=0.1, h2=0.0, discard=0.0)
    results = _write(tmp_path, rates)
    lines = results.read_text(encoding="utf-8").splitlines()
    swapped = [
        line.replace('"heldout/000"', '"heldout/999"') if '"condition": "H2"' in line else line
        for line in lines
    ]
    results.write_text("\n".join(swapped) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="task set"):
        hc.analyse(results, expected_tasks=300, expected_samples=3)


def test_main_writes_json_and_markdown(tmp_path):
    results = _write(tmp_path, _rates(300, b1=0.3, h3=0.1, h2=0.0, discard=0.0))
    levels = _levels(tmp_path)
    code = hc.main(
        [str(results), "--output-dir", str(tmp_path / "out"), "--levels-tasks", str(levels)]
    )
    assert code == 0
    payload = json.loads((tmp_path / "out" / "confirmatory.json").read_text(encoding="utf-8"))
    assert [item["name"] for item in payload["primary"]] == list(hc.PRIMARY_NAMES)
    assert "Holm" in (tmp_path / "out" / "confirmatory.md").read_text(encoding="utf-8")


def test_preregistration_names_the_frozen_settings():
    text = PREREG.read_text(encoding="utf-8")
    for name in hc.PRIMARY_NAMES:
        assert name in text
    assert str(hc.BOOTSTRAP_SEED) in text
    assert str(hc.RESAMPLES) in text
    assert "wishrec.analysis.heldout_confirmatory" in text
