"""Detector pipeline tests: CV fold isolation, end-to-end training, ECE and TF-IDF (issue #11).

Everything here uses synthetic data and injected embeddings; nothing loads the real encoder.
"""

from __future__ import annotations

import json
from functools import partial

import numpy as np
import pytest
from sklearn.model_selection import KFold

from test_detector import write_synthetic_artifact
from wishrec.detector import cv, train
from wishrec.detector.baselines import fit_tfidf_logistic
from wishrec.detector.calibration import expected_calibration_error, reliability_table
from wishrec.detector.constants import LABELS, QUESTION_COUNT_RANGE
from wishrec.detector.trained import load_detector

# --------------------------------------------------------------------------- CV isolation


def _cv_problem(n: int = 60, dimension: int = 12, seed: int = 3):
    rng = np.random.default_rng(seed)
    Y = (rng.random((n, len(LABELS))) < 0.4).astype(np.float64)
    X = rng.normal(size=(n, dimension)) + 1.5 * Y @ rng.normal(size=(len(LABELS), dimension))
    texts = [
        f"wish {'alpha' if row[0] else 'beta'} {'gamma' if row[1] else 'delta'} {i}"
        for i, row in enumerate(Y)
    ]
    return texts, X, Y


def _fast_head(monkeypatch) -> None:
    """Shorten head training; the isolation properties do not depend on convergence."""
    monkeypatch.setattr(cv, "fit_encoder_head", partial(cv.fit_encoder_head, epochs=15))


def test_cross_validate_never_lets_an_outer_test_row_reach_fit_selection_or_calibration(
    monkeypatch,
):
    _fast_head(monkeypatch)
    texts, X, Y = _cv_problem()
    seed, folds = 11, 5
    splits = list(KFold(n_splits=folds, shuffle=True, random_state=seed).split(np.arange(len(Y))))
    state = {"fold": -1}
    seen = {"fits": 0, "queries": 0, "calibrations": 0, "selections": 0}

    def current() -> tuple[set[int], set[int]]:
        train_idx, test_idx = splits[state["fold"]]
        return set(train_idx.tolist()), set(test_idx.tolist())

    def guard_predict(predict, *, allow_test: bool):
        def wrapped(idx):
            rows = {int(i) for i in np.asarray(idx)}
            train_rows, test_rows = current()
            # Inner predictions stay inside the outer train rows; the final outer
            # prediction is the only call allowed to touch exactly the test rows.
            assert rows <= train_rows or (allow_test and rows == test_rows)
            seen["queries"] += 1
            return predict(idx)

        return wrapped

    def guard_fit(real_fit, *, idx_position: int, starts_fold: bool = False):
        def wrapped(*args, **kwargs):
            rows = {int(i) for i in np.asarray(args[idx_position])}
            if starts_fold:
                state["fold"] += 1
            assert rows <= current()[0], "a fit saw rows outside the outer training fold"
            assert not rows & current()[1]
            seen["fits"] += 1
            predict, info = real_fit(*args, **kwargs)
            return guard_predict(predict, allow_test=True), info

        return wrapped

    real_prior, real_tfidf, real_encoder = cv.fit_prior, cv.fit_tfidf_logistic, cv.fit_encoder_head
    monkeypatch.setattr(cv, "fit_prior", guard_fit(real_prior, idx_position=1, starts_fold=True))
    monkeypatch.setattr(cv, "fit_tfidf_logistic", guard_fit(real_tfidf, idx_position=2))
    monkeypatch.setattr(cv, "fit_encoder_head", guard_fit(real_encoder, idx_position=2))

    real_calibrators, real_brier = cv.fit_calibrators, cv._mean_brier

    def guard_calibrators(probabilities, labels, **kwargs):
        # Calibrators are fitted on the outer-train labels only.
        assert np.array_equal(labels, Y[splits[state["fold"]][0]])
        seen["calibrations"] += 1
        return real_calibrators(probabilities, labels, **kwargs)

    def guard_brier(probabilities, labels):
        assert np.array_equal(labels, Y[splits[state["fold"]][0]])
        seen["selections"] += 1
        return real_brier(probabilities, labels)

    monkeypatch.setattr(cv, "fit_calibrators", guard_calibrators)
    monkeypatch.setattr(cv, "_mean_brier", guard_brier)

    cv.cross_validate(texts, X, Y, seed=seed, folds=folds)

    assert state["fold"] == folds - 1
    # prior + (5 inner x 2 C + 1) tfidf + (5 inner x 3 L2 + 1) encoder fits per fold.
    assert seen["fits"] == folds * (1 + 5 * 2 + 1 + 5 * 3 + 1)
    assert seen["calibrations"] == folds * 2
    assert seen["selections"] > 0
    assert seen["queries"] > 0


def test_cross_validate_predictions_ignore_the_labels_of_the_outer_test_fold(monkeypatch):
    _fast_head(monkeypatch)
    texts, X, Y = _cv_problem(n=50, dimension=8)
    seed, folds = 5, 5
    _, test_idx = next(iter(KFold(n_splits=folds, shuffle=True, random_state=seed).split(Y)))
    flipped = Y.copy()
    flipped[test_idx] = 1.0 - flipped[test_idx]
    kwargs = {
        "seed": seed,
        "folds": folds,
        "encoder_l2_candidates": (0.1,),
        "tfidf_c_candidates": (1.0,),
    }
    original = cv.cross_validate(texts, X, Y, **kwargs)
    changed = cv.cross_validate(texts, X, flipped, **kwargs)
    for method in ("prior", "tfidf", "encoder"):
        assert np.array_equal(original["oof"][method][test_idx], changed["oof"][method][test_idx])
    assert not np.array_equal(original["oof"]["prior"], changed["oof"]["prior"])


# ----------------------------------------------------------------------- end-to-end training


def test_train_detector_end_to_end_on_synthetic_embeddings(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks.jsonl"
    records = write_synthetic_artifact(tasks, train=500, heldout=40)
    monkeypatch.setattr(train, "HEAD_EPOCHS", 15)
    monkeypatch.setattr(cv, "fit_encoder_head", partial(cv.fit_encoder_head, epochs=15))

    rng = np.random.default_rng(0)
    Y = np.asarray([[float(r["field_presence"][label]) for label in LABELS] for r in records[:500]])
    projection = rng.normal(size=(len(LABELS), 1024))
    X = Y @ projection + rng.normal(size=(500, 1024))
    by_text = {f"Wish number {i}.": X[i] for i in range(500)}

    output = tmp_path / "out"
    result = train.train_detector(
        tasks_path=tasks, output_dir=output, embeddings=X, folds=3, seed=7, run_id="rtest"
    )

    for name in (
        "model.json",
        "metrics.json",
        "manifest.json",
        "cv_predictions.jsonl",
        "report.md",
    ):
        assert (output / name).is_file()
    assert not list(output.glob("*.part"))
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    model = json.loads((output / "model.json").read_text(encoding="utf-8"))
    assert metrics["data"]["heldout_tasks_used"] == 0
    assert manifest["heldout_untouched"] is True
    assert metrics["data"]["tasks"] == 500
    assert manifest["artifacts"]["model_sha256"] == train._sha256_file(output / "model.json")
    assert model["threshold"] == manifest["threshold"] == result["model"]["threshold"]
    assert model["name"].endswith("/rtest")
    assert len(model["calibrators"]) == len(LABELS)
    assert metrics["h3"]["threshold_calibration"]["within_range"] is True

    detector = load_detector(
        output / "model.json", encoder_fn=lambda texts: np.stack([by_text[t] for t in texts])
    )
    probabilities = detector.predict_proba(["Wish number 3.", "Wish number 4."])
    assert probabilities.shape == (2, len(LABELS))
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    chosen = detector.select_questions("Wish number 3.")
    assert QUESTION_COUNT_RANGE[0] <= len(chosen) <= QUESTION_COUNT_RANGE[1]
    assert "intent" not in {item.category for item in chosen}


def test_train_detector_rejects_embeddings_of_the_wrong_shape(tmp_path):
    tasks = tmp_path / "tasks.jsonl"
    write_synthetic_artifact(tasks, train=500, heldout=10)
    with pytest.raises(ValueError, match="embeddings have shape"):
        train.train_detector(
            tasks_path=tasks, output_dir=tmp_path / "o", embeddings=np.zeros((500, 8))
        )


# ----------------------------------------------------------------------- ECE / reliability


def test_reliability_table_and_ece_on_a_hand_computed_example():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])
    rows = reliability_table(labels, probabilities, bins=2)
    assert [row["count"] for row in rows] == [2, 2]
    assert rows[0]["mean_predicted"] == pytest.approx(0.15)
    assert rows[0]["observed_rate"] == 0.0
    assert rows[0]["gap"] == pytest.approx(-0.15)
    assert rows[1]["mean_predicted"] == pytest.approx(0.85)
    assert rows[1]["observed_rate"] == 1.0
    assert rows[1]["gap"] == pytest.approx(0.15)
    assert expected_calibration_error(labels, probabilities, bins=2) == pytest.approx(0.15)


def test_reliability_table_edges_and_empty_bins():
    # 0.5 opens the second bin and 1.0 is closed into the last bin; bin 1 stays empty.
    rows = reliability_table(np.array([1, 1]), np.array([0.5, 1.0]), bins=4)
    assert [row["count"] for row in rows] == [0, 0, 1, 1]
    assert rows[0]["mean_predicted"] is None
    assert "gap" not in rows[0]
    assert rows[0]["range"] == [0.0, 0.25]
    assert rows[3]["range"] == [0.75, 1.0]


def test_ece_is_zero_for_perfect_and_empty_inputs():
    assert expected_calibration_error(np.array([0, 1]), np.array([0.0, 1.0])) == 0.0
    assert expected_calibration_error(np.array([]), np.array([])) == 0.0


# --------------------------------------------------------------------------- TF-IDF baseline


def _tfidf_problem():
    texts = [f"parse the {'json' if i % 2 else 'xml'} payload variant {i % 5}" for i in range(40)]
    Y = np.zeros((40, 3))
    Y[:, 0] = [i % 2 for i in range(40)]  # keyword-determined
    Y[:, 1] = 1.0  # constant positive
    Y[:, 2] = 0.0  # constant negative
    return texts, Y


def test_tfidf_baseline_learns_a_keyword_and_smooths_constant_labels():
    texts, Y = _tfidf_problem()
    train_idx = np.arange(0, 30)
    predict, info = fit_tfidf_logistic(texts, Y, train_idx, C=10.0)
    probabilities = predict(np.arange(30, 40))
    assert probabilities.shape == (10, 3)
    json_rows = np.array([i % 2 == 1 for i in range(30, 40)])
    assert probabilities[json_rows, 0].min() > probabilities[~json_rows, 0].max()
    assert np.allclose(probabilities[:, 1], (30 + 1.0) / (30 + 2.0))
    assert np.allclose(probabilities[:, 2], 1.0 / (30 + 2.0))
    assert info["constant_labels"] == [1, 2]
    assert info["train_rows"] == 30
    assert info["vocabulary_size"] > 0


def test_tfidf_baseline_vocabulary_comes_from_the_training_rows_only():
    texts, Y = _tfidf_problem()
    texts = [*texts[:30], *(text + " zzzzunseen zzzzunseen" for text in texts[30:])]
    _, with_test_tokens = fit_tfidf_logistic(texts, Y, np.arange(30))
    _, without = fit_tfidf_logistic(texts[:30], Y[:30], np.arange(30))
    assert with_test_tokens["vocabulary_size"] == without["vocabulary_size"]
