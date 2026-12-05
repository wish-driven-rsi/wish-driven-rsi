"""Tests for the paper figures: data loading, ordering, artifact checks and the CLI."""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from wishrec.analysis import figures
from wishrec.harness.bootstrap import build_bootstrap
from wishrec.harness.conditions import CONDITION_ORDER

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "results" / "runs" / "r3-pilot" / "bootstrap.json"
V1 = ROOT / "results" / "runs" / "r2b-pilot" / "bootstrap.json"
HELDOUT = ROOT / "results" / "runs" / "r4-heldout" / "confirmatory.json"


def _passed(task: int, sample: int, c_index: int) -> bool:
    """Deterministic synthetic outcome whose task means vary across tasks and conditions."""
    return (7 * task + 3 * sample + 5 * c_index) % 4 == 0


def _write_run(directory: Path, *, tasks: int = 6) -> Path:
    """Write a synthetic run (all nine conditions) and its bootstrap.json; return the latter."""
    directory.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "condition": condition,
            "task_key": f"pilot/{task}",
            "sample_index": sample,
            "pass": _passed(task, sample, c_index),
        }
        for c_index, condition in enumerate(CONDITION_ORDER)
        for task in range(tasks)
        for sample in range(3)
    ]
    results = directory / "results.jsonl"
    results.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    payload = build_bootstrap(results, resamples=200, seed=7)
    path = directory / "bootstrap.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_figure_order_covers_every_condition_once() -> None:
    order = figures.condition_order()
    assert sorted(order) == sorted(CONDITION_ORDER)
    assert order[:2] == ("B1", "H0")
    assert order[-2:] == ("B2", "B3")
    assert [figures.condition_group(name) for name in ("H2", "H3", "DISCARD")] == [
        "clarification"
    ] * 3
    with pytest.raises(KeyError):
        figures.condition_group("H5")


def test_paper_names_match_the_paper() -> None:
    assert figures.paper_name("DISCARD") == "H3$^{-}$"
    assert figures.paper_name("H3") == "H3"
    contrast = figures.ContrastEstimate("DISCARD-H3", "DISCARD", "H3", -0.1, -0.2, 0.0, False)
    assert figures.contrast_label(contrast) == "H3$^{-}$ \N{MINUS SIGN} H3"


def test_condition_estimates_reuse_the_recorded_bootstrap(tmp_path: Path) -> None:
    path = _write_run(tmp_path / "run")
    payload = json.loads(path.read_text(encoding="utf-8"))
    estimates = figures.condition_estimates(path)
    assert [item.condition for item in estimates] == list(figures.condition_order())
    for item in estimates:
        assert item.pass_at_1 == pytest.approx(payload["conditions"][item.condition]["pass_at_1"])
        assert 0.0 <= item.ci_low <= item.pass_at_1 <= item.ci_high <= 1.0
        assert item.group == figures.condition_group(item.condition)
    # A different seed gives different intervals, so the recorded seed is really used.
    payload["bootstrap"]["seed"] = 8
    path.write_text(json.dumps(payload), encoding="utf-8")
    reseeded = figures.condition_estimates(path)
    assert any(
        (a.ci_low, a.ci_high) != (b.ci_low, b.ci_high)
        for a, b in zip(estimates, reseeded, strict=True)
    )


def test_condition_estimates_reject_a_drifted_results_file(tmp_path: Path) -> None:
    path = _write_run(tmp_path / "run")
    results = tmp_path / "run" / "results.jsonl"
    results.write_text(results.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        figures.condition_estimates(path)


def test_condition_estimates_reject_a_mismatched_point_estimate(tmp_path: Path) -> None:
    path = _write_run(tmp_path / "run")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["conditions"]["H3"]["pass_at_1"] += 0.01
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="H3"):
        figures.condition_estimates(path)


def test_load_bootstrap_requires_the_used_fields(tmp_path: Path) -> None:
    path = tmp_path / "bootstrap.json"
    path.write_text(json.dumps({"conditions": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        figures.load_bootstrap(path)


def test_load_bootstrap_rejects_a_non_95_percent_interval(tmp_path: Path) -> None:
    """The figures label every interval 95%, so another alpha must not render."""
    payload = {
        "bootstrap": {"resamples": 2000, "seed": 1, "alpha": 0.10},
        "conditions": {},
        "contrasts": {},
        "results": "results.jsonl",
        "results_sha256": "",
    }
    path = tmp_path / "bootstrap.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="alpha"):
        figures.load_bootstrap(path)


def test_contrast_estimates_follow_the_figure_order(tmp_path: Path) -> None:
    path = _write_run(tmp_path / "run")
    estimates = figures.contrast_estimates(path)
    assert [item.name for item in estimates] == list(figures.CONTRAST_ORDER)
    with pytest.raises(ValueError, match="not recorded"):
        figures.contrast_estimates(path, order=("H5-H0",))
    # The reverse of a recorded contrast is derived by negation.
    (forward,) = figures.contrast_estimates(path, order=("H3-H2",))
    (reverse,) = figures.contrast_estimates(path, order=("H2-H3",))
    assert reverse == figures.negate_contrast(forward)


def test_committed_artifacts_load_with_recorded_values() -> None:
    estimates = {item.condition: item for item in figures.condition_estimates(V2)}
    recorded = json.loads(V2.read_text(encoding="utf-8"))
    assert estimates["B1"].pass_at_1 == pytest.approx(recorded["conditions"]["B1"]["pass_at_1"])
    assert all(e.ci_low < e.pass_at_1 < e.ci_high for e in estimates.values())
    # The marginal intervals overlap even though the paired B1-H0 contrast excludes zero.
    assert estimates["B1"].ci_low < estimates["H0"].ci_high
    v1 = figures.contrast_estimates(V1)
    v2 = figures.contrast_estimates(V2)
    by_name = {item["name"]: item for item in recorded["contrasts"]}
    for item in v2:
        # The answers contrast is drawn as H3-DISCARD; the artifact records DISCARD-H3.
        sign, key = (1.0, item.name) if item.name in by_name else (-1.0, f"{item.b}-{item.a}")
        assert item.difference == sign * by_name[key]["difference"]
        limits = (sign * by_name[key]["ci_low"], sign * by_name[key]["ci_high"])
        assert (item.ci_low, item.ci_high) == (min(limits), max(limits))
    # The v1 harms the paper discusses exclude zero in v1 only.
    flags = {
        item.name: (a.excludes_zero, item.excludes_zero) for a, item in zip(v1, v2, strict=True)
    }
    assert flags["H1-H0"] == (True, False)
    assert flags["H3-DISCARD"] == (True, False)
    assert flags["B1-H0"] == (True, True)


def test_cli_writes_reproducible_pdfs(tmp_path: Path) -> None:
    outputs = []
    for name in ("first", "second"):
        out = tmp_path / name
        assert (
            figures.main(
                [
                    "--v2-bootstrap",
                    str(V2),
                    "--v1-bootstrap",
                    str(V1),
                    "--confirmatory",
                    str(HELDOUT),
                    "--output-dir",
                    str(out),
                ]
            )
            == 0
        )
        written = [
            out / figures.CONDITIONS_FIGURE,
            out / figures.CONTRASTS_FIGURE,
            out / figures.HELDOUT_FIGURE,
        ]
        for path in written:
            assert path.read_bytes().startswith(b"%PDF")
        outputs.append([path.read_bytes() for path in written])
    assert outputs[0] == outputs[1]


def test_cli_reports_missing_artifacts(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        figures.main(["--v2-bootstrap", str(tmp_path / "absent.json")])


def test_intervals_are_percentiles_of_resampled_task_means(tmp_path: Path) -> None:
    path = _write_run(tmp_path / "run", tasks=4)
    h3 = next(e for e in figures.condition_estimates(path) if e.condition == "H3")
    # Independent recomputation: H3's task means, then the
    # percentile interval over the same seeded task resamples bootstrap.py draws.
    c_index = CONDITION_ORDER.index("H3")
    means = np.array([np.mean([_passed(task, s, c_index) for s in range(3)]) for task in range(4)])
    indices = np.random.default_rng(7).integers(0, 4, size=(200, 4))
    low, high = np.quantile(means[indices].mean(axis=1), [0.025, 0.975])
    assert (h3.ci_low, h3.ci_high) == pytest.approx((low, high))


def test_format_pp_uses_true_minus_and_no_negative_zero() -> None:
    assert figures.format_pp(0.12) == "+12.0"
    assert figures.format_pp(-0.0233) == "\N{MINUS SIGN}2.3"
    assert figures.format_pp(-0.0001) == "0.0"
    assert figures.format_interval(-0.06, 0.0733) == "[\N{MINUS SIGN}6.0, +7.3]"


def test_contrast_rows_leave_a_gap_after_the_h0_block() -> None:
    contrasts = figures.contrast_estimates(V2)
    rows = figures.contrast_rows(contrasts)
    steps = [round(a - b, 6) for a, b in pairwise(rows)]
    gap = [item.name for item in contrasts].index("H3-H2")
    assert steps == [1.5 if index == gap - 1 else 1.0 for index in range(len(steps))]


def _write_confirmatory(directory: Path, **overrides: object) -> Path:
    """Write a minimal confirmatory.json beside a results file whose hash it records."""
    directory.mkdir(parents=True, exist_ok=True)
    results = directory / "results.jsonl"
    results.write_text('{"condition": "H0"}\n', encoding="utf-8")
    primary = [
        {
            "name": name,
            "a": name.split("-")[0],
            "b": name.split("-")[1],
            "difference": d,
            "ci_low": lo,
            "ci_high": hi,
        }
        for name, d, lo, hi in (
            ("B1-H0", 0.06, 0.017, 0.106),
            ("H3-H0", -0.012, -0.057, 0.032),
            ("H2-H0", -0.003, -0.033, 0.027),
            ("H3-DISCARD", 0.024, -0.018, 0.068),
        )
    ]
    payload: dict[str, object] = {
        "alpha": 0.05,
        "cap_rule": "preregistered",
        "primary": primary,
        "results": "results/runs/x/results.jsonl",
        "results_sha256": figures.sha256_file(results),
    }
    payload.update(overrides)
    path = directory / "confirmatory.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_negate_contrast_flips_direction_and_limits() -> None:
    recorded = figures.ContrastEstimate("DISCARD-H3", "DISCARD", "H3", -0.02, -0.09, 0.05, False)
    flipped = figures.negate_contrast(recorded)
    assert (flipped.name, flipped.a, flipped.b) == ("H3-DISCARD", "H3", "DISCARD")
    assert (flipped.difference, flipped.ci_low, flipped.ci_high) == (0.02, -0.05, 0.09)
    assert figures.negate_contrast(flipped) == recorded


def test_pilot_primary_contrasts_use_the_preregistered_direction() -> None:
    pilot = figures.pilot_primary_contrasts(V2)
    assert [item.name for item in pilot] == list(figures.PRIMARY_ORDER)
    recorded = {item.name: item for item in figures.contrast_estimates(V2, order=("DISCARD-H3",))}
    answers = pilot[-1]
    assert answers.difference == -recorded["DISCARD-H3"].difference
    assert (answers.ci_low, answers.ci_high) == (
        -recorded["DISCARD-H3"].ci_high,
        -recorded["DISCARD-H3"].ci_low,
    )


def test_heldout_primary_contrasts_read_the_committed_analysis() -> None:
    heldout = figures.heldout_primary_contrasts(HELDOUT)
    recorded = json.loads(HELDOUT.read_text(encoding="utf-8"))
    by_name = {item["name"]: item for item in recorded["primary"]}
    assert [item.name for item in heldout] == list(figures.PRIMARY_ORDER)
    for item in heldout:
        assert item.difference == by_name[item.name]["difference"]
        assert item.excludes_zero == (by_name[item.name]["decision"] == "confirmed")
    labels = figures.primary_labels(heldout)
    assert labels[0] == "P1  B1 \N{MINUS SIGN} H0"
    assert labels[-1] == "P4  H3 \N{MINUS SIGN} H3$^{-}$"


def test_heldout_primary_contrasts_reject_bad_artifacts(tmp_path: Path) -> None:
    good = _write_confirmatory(tmp_path / "good")
    assert len(figures.heldout_primary_contrasts(good)) == 4
    with pytest.raises(ValueError, match="cap rule"):
        figures.heldout_primary_contrasts(
            _write_confirmatory(tmp_path / "cap", cap_rule="final_workspace")
        )
    with pytest.raises(ValueError, match="alpha"):
        figures.heldout_primary_contrasts(_write_confirmatory(tmp_path / "alpha", alpha=0.1))
    with pytest.raises(ValueError, match="sha256"):
        figures.heldout_primary_contrasts(
            _write_confirmatory(tmp_path / "hash", results_sha256="0" * 64)
        )
    with pytest.raises(ValueError, match="not recorded"):
        figures.heldout_primary_contrasts(_write_confirmatory(tmp_path / "few", primary=[]))
    bare = tmp_path / "bare.json"
    bare.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        figures.heldout_primary_contrasts(bare)


def test_plot_contrasts_requires_one_label_per_row(tmp_path: Path) -> None:
    pilot = figures.pilot_primary_contrasts(V2)
    with pytest.raises(ValueError, match="label"):
        figures.plot_contrasts(
            pilot, pilot, tmp_path / "x.pdf", runs=("pilot", "heldout"), labels=["only one"]
        )
