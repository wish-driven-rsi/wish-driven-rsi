"""Calibration and policy correctness for the trained detector (issue #11)."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from wishrec.detector import calibration
from wishrec.detector.calibration import (
    apply_platt,
    calibrate_threshold,
    fit_platt,
    selection_counts,
)
from wishrec.detector.constants import LABELS, UTILITY
from wishrec.detector.head import fit_linear_head
from wishrec.detector.trained import TrainedDetector


class _FailedOptimisation:
    """Stand-in for a scipy ``OptimizeResult`` whose optimizer did not converge."""

    success = False
    x = np.array([3.0, 4.0])


def test_platt_optimizer_failure_is_flagged_and_logged(monkeypatch, caplog):
    monkeypatch.setattr(calibration, "minimize", lambda *args, **kwargs: _FailedOptimisation())
    probabilities = np.linspace(0.05, 0.95, 20)
    labels = (probabilities > 0.5).astype(float)
    with caplog.at_level(logging.WARNING, logger=calibration.__name__):
        fitted = fit_platt(probabilities, labels)
    assert fitted["optimizer_failed"] is True
    assert (fitted["slope"], fitted["intercept"]) == (1.0, 0.0)
    assert any("identity" in record.getMessage() for record in caplog.records)


def test_platt_success_does_not_add_the_failure_flag():
    probabilities = np.linspace(0.05, 0.95, 20)
    labels = (probabilities > 0.5).astype(float)
    assert "optimizer_failed" not in fit_platt(probabilities, labels)


def test_calibrator_records_without_the_flag_still_apply():
    legacy = {"slope": 1.0, "intercept": 0.0, "constant": False, "rate": None}
    assert apply_platt(np.array([0.25]), legacy)[0] == pytest.approx(0.25)


def test_threshold_is_not_rounded_across_a_score():
    # The midpoint of 0.3 and 0.30000003 is 0.300000015; rounding it to six decimals gives
    # 0.3, which flips the first row's third score into the selection (mean 2.5 -> 3.0).
    scores = np.array([[0.9, 0.9, 0.3], [0.9, 0.9, 0.30000003]])
    result = calibrate_threshold(scores, target=2.5)
    midpoint = (0.3 + 0.30000003) / 2.0
    assert result["threshold"] == midpoint
    assert result["mean_questions"] == 2.5
    assert selection_counts(scores, result["threshold"]).mean() == result["mean_questions"]


def _model(utility: dict[str, float] | None, dimension: int = 8) -> dict:
    head = fit_linear_head(
        np.random.default_rng(0).normal(size=(40, dimension)),
        np.tile([1.0, 1.0, 1.0, 0.0, 0.0], (40, 1)),
        epochs=5,
    )
    model: dict = {
        "labels": list(LABELS),
        "head": head.to_dict(),
        # Constant calibrators pin every presence probability at 0.5.
        "calibrators": [
            {"slope": 0.0, "intercept": 0.0, "constant": True, "rate": 0.5} for _ in LABELS
        ],
        "threshold": 0.3,
        "training": {},
    }
    if utility is not None:
        model["policy"] = {"utility": utility}
    return model


def _fixed(texts: list[str]) -> np.ndarray:
    return np.ones((len(texts), 8))


def test_select_questions_uses_the_stored_utility():
    stored = dict.fromkeys(LABELS, 0.0)
    stored.update(examples=1.0, signature_types=1.0)
    detector = TrainedDetector(_model(stored), encoder_fn=_fixed)
    chosen = detector.select_questions("wish")
    assert {item.category for item in chosen} == {"examples", "signature_types"}
    assert all(item.score == 0.5 for item in chosen)


def test_select_questions_matches_the_global_utility_when_stored_utility_is_identical():
    stored = TrainedDetector(_model(dict(UTILITY)), encoder_fn=_fixed).select_questions("wish")
    absent = TrainedDetector(_model(None), encoder_fn=_fixed).select_questions("wish")
    assert stored == absent
    assert {item.category for item in stored} == {"constraints", "error_behaviour"}


def test_detector_name_follows_the_model_run_id():
    assert TrainedDetector(_model(None), encoder_fn=_fixed).name == "trained-silence-detector/r1"
    model = _model(None)
    model["training"] = {"run_id": "r2"}
    assert TrainedDetector(model, encoder_fn=_fixed).name == "trained-silence-detector/r2"


@pytest.mark.parametrize(
    ("path", "name"),
    [
        ("results/detector/model.json", "trained-silence-detector/r1"),
        ("results/detector-smoothed/model.json", "trained-silence-detector/r2"),
    ],
)
def test_committed_models_keep_their_policy_under_the_stored_utility(path, name):
    """Committed artifacts store the global utility, so selection is unchanged by item 3."""
    from wishrec.config import REPO_ROOT
    from wishrec.detector.trained import load_detector

    detector = load_detector(REPO_ROOT / path, encoder_fn=_fixed_1024)
    assert detector.utility == UTILITY
    assert detector.name == name
    assert all("optimizer_failed" not in record for record in detector.calibrators)


def _fixed_1024(texts: list[str]) -> np.ndarray:
    return np.ones((len(texts), 1024))
