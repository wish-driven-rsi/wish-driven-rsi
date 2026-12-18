#!/usr/bin/env python3
"""Three-label detector architecture study (frozen encoders, heads, baselines).

Same outer folds (KFold, shuffle, seed 20261121), inner-fold selection/calibration, and
three varying labels (examples, constraints, error_behaviour) after dropping the two
near-constant labels (intent, signature_types).
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from sklearn.metrics import f1_score  # noqa: E402

from wishrec.detector.baselines import fit_prior, fit_tfidf_logistic  # noqa: E402
from wishrec.detector.calibration import (  # noqa: E402
    apply_calibrators,
    brier_score,
    expected_calibration_error,
    fit_calibrators,
)
from wishrec.detector.constants import (  # noqa: E402
    ENCODER_L2_CANDIDATES,
    INNER_CALIBRATION_FOLDS,
    TFIDF_C_CANDIDATES,
)
from wishrec.detector.data import train_dataset  # noqa: E402
from wishrec.detector.head import fit_linear_head  # noqa: E402
from wishrec.detector.metrics import auroc  # noqa: E402

Array = npt.NDArray[Any]
Index = Any  # row indices: list, tuple or integer ndarray
PredictFn = Callable[[Index], Array]
FitFactory = Callable[[Any], Callable[[Index], tuple[PredictFn, dict[str, Any]]]]

LABELS3 = ("examples", "constraints", "error_behaviour")
SEED = 20261121
FOLDS = 5
OUT = ROOT / "results" / "analysis" / "arch-study"
CACHE = ROOT / "results" / "cache" / "arch-study"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)


def fit_encoder_head3(
    embeddings: Array,
    Y: Array,
    train_idx: Index,
    *,
    seed: int = SEED,
    epochs: int = 600,
    learning_rate: float = 0.01,
    l2: float = 0.1,
) -> tuple[PredictFn, dict[str, Any]]:
    """Linear head wrapper using the three-label vocabulary."""
    train_idx = np.asarray(train_idx)
    head = fit_linear_head(
        np.asarray(embeddings)[train_idx],
        np.asarray(Y)[train_idx],
        labels=LABELS3,
        seed=seed,
        epochs=epochs,
        learning_rate=learning_rate,
        l2=l2,
    )

    def predict(idx: Index) -> Array:
        return head.predict_proba(np.asarray(embeddings)[np.asarray(idx)])

    return predict, {"head": head, "l2": l2}


def mean_brier(p: Array, y: Array) -> float:
    """Mean squared error between probabilities and binary targets."""
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def inner_select_calibrate(
    fit_factory: FitFactory,
    candidates: Sequence[Any],
    Y: Array,
    train_idx: Index,
    *,
    seed: int,
) -> tuple[PredictFn, dict[str, Any], dict[str, Any]]:
    """Mirror wishrec.detector.cv._inner_select_and_calibrate for three labels."""
    train_idx = np.asarray(train_idx)
    inner = KFold(n_splits=INNER_CALIBRATION_FOLDS, shuffle=True, random_state=seed + 1)
    inner_probs = {c: np.zeros((len(train_idx), Y.shape[1])) for c in candidates}
    for itr, ite in inner.split(np.arange(len(train_idx))):
        for c in candidates:
            pred, _ = fit_factory(c)(train_idx[itr])
            inner_probs[c][ite] = pred(train_idx[ite])
    scores = {c: mean_brier(inner_probs[c], Y[train_idx]) for c in candidates}
    selected = min(candidates, key=lambda c: scores[c])
    calibrators = fit_calibrators(inner_probs[selected], Y[train_idx], label_names=LABELS3)
    pred, info = fit_factory(selected)(train_idx)

    def calibrated(idx: Index) -> Array:
        return apply_calibrators(pred(np.asarray(idx)), calibrators)

    return calibrated, info, {"selected": selected, "scores": scores, "calibrators": calibrators}


def fit_mlp_head_factory(
    embeddings: Array,
    Y: Array,
    *,
    seed: int,
    hidden: int,
    dropout: float,
    wd: float,
    lr: float = 0.01,
    epochs: int = 600,
) -> Callable[[Any], tuple[PredictFn, dict[str, Any]]]:
    """Full-batch MLP head (one hidden layer) on standardized embeddings; mirrors linear head."""
    import torch

    X = np.asarray(embeddings, dtype=np.float64)

    def train_on(train_idx: Index) -> tuple[PredictFn, dict[str, Any]]:
        train_idx = np.asarray(train_idx)
        x = X[train_idx]
        y = Y[train_idx]
        mean = x.mean(axis=0)
        scale = x.std(axis=0)
        scale = np.where(scale < 1e-8, 1.0, scale)
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        model = torch.nn.Sequential(
            torch.nn.Linear(x.shape[1], hidden),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, Y.shape[1]),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        xt = torch.tensor((x - mean) / scale, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(xt), yt)
            loss.backward()
            opt.step()
        model.eval()

        def predict(idx: Index) -> Array:
            z = torch.tensor((X[np.asarray(idx)] - mean) / scale, dtype=torch.float32)
            with torch.no_grad():
                return torch.sigmoid(model(z)).numpy().astype(np.float64)

        return predict, {
            "hidden": hidden,
            "dropout": dropout,
            "wd": wd,
            "lr": lr,
            "epochs": epochs,
        }

    return train_on


def encode_texts(name: str, texts: Sequence[str], *, trust_remote_code: bool = False) -> Array:
    """Encode texts with a sentence-transformers model, caching the vectors as .npy."""
    slug = name.replace("/", "__")
    path = CACHE / f"{slug}.npy"
    if path.exists():
        return np.load(path)
    from sentence_transformers import SentenceTransformer

    device = "mps" if __import__("torch").backends.mps.is_available() else "cpu"
    model = SentenceTransformer(name, device=device, trust_remote_code=trust_remote_code)
    vec = model.encode(
        list(texts), batch_size=32, normalize_embeddings=True, show_progress_bar=False
    )
    vec = np.asarray(vec, dtype=np.float32)
    np.save(path, vec)
    return vec


def _rounded_auroc(y: Array, p: Array) -> float | None:
    """AUROC rounded to 6 places, or None when undefined."""
    value = auroc(y, p)
    return None if value is None else round(value, 6)


def metrics_from_oof(Y: Array, probs: Array) -> dict[str, Any]:
    """Macro-F1, per-label F1/AUROC, Brier and ECE for out-of-fold probabilities."""
    pred = (np.asarray(probs) >= 0.5).astype(int)
    f1 = {k: float(f1_score(Y[:, i], pred[:, i], zero_division=0)) for i, k in enumerate(LABELS3)}
    return {
        "macro_f1_3": round(float(np.mean(list(f1.values()))), 6),
        "macro_f1_5": round(0.4 + 0.6 * float(np.mean(list(f1.values()))), 6),
        "f1": {k: round(float(v), 6) for k, v in f1.items()},
        "auroc": {k: _rounded_auroc(Y[:, i], probs[:, i]) for i, k in enumerate(LABELS3)},
        "brier": round(brier_score(Y, probs), 6),
        "ece": round(expected_calibration_error(Y, probs, bins=10), 6),
    }


def main() -> None:
    """Run every frozen/baseline row and write metrics_frozen.json and the OOF npz."""
    t0 = time.time()
    data = train_dataset(smoothing_path=ROOT / "results/runs/r2b-pilot/smoothing/wishes.jsonl")
    texts = data["texts"]
    Y5 = np.asarray(data["labels"], dtype=np.float64)
    from wishrec.detector.constants import LABELS as LABELS5

    cols = [LABELS5.index(k) for k in LABELS3]
    Y = Y5[:, cols]
    keys = data["keys"]
    n = len(texts)
    outer = list(KFold(n_splits=FOLDS, shuffle=True, random_state=SEED).split(np.arange(n)))
    results: dict[str, Any] = {}
    oof: dict[str, Any] = {}

    def run_method(
        name: str,
        fit_factory: FitFactory,
        candidates: Sequence[Any],
        *,
        skip_calibration: bool = False,
    ) -> None:
        t = time.time()
        prob = np.zeros((n, len(LABELS3)))
        fold_records: list[dict[str, Any]] = []
        for fi, (tr, te) in enumerate(outer):
            if skip_calibration:
                pred, _info = fit_factory(candidates[0])(tr)
                prob[te] = pred(te)
                fold_records.append({"fold": fi, "selected": candidates[0]})
                continue
            cal, _info, sel = inner_select_calibrate(fit_factory, candidates, Y, tr, seed=SEED + fi)
            prob[te] = cal(te)
            fold_records.append(
                {
                    "fold": fi,
                    "selected": sel["selected"],
                    "scores": {str(k): round(v, 6) for k, v in sel["scores"].items()},
                }
            )
        oof[name] = prob
        results[name] = {
            **metrics_from_oof(Y, prob),
            "seconds": round(time.time() - t, 1),
            "folds": fold_records,
        }
        r = results[name]
        print(
            f"{name}: macro3={r['macro_f1_3']:.3f} auc ex/cons/err="
            f"{r['auroc']['examples']:.3f}/{r['auroc']['constraints']:.3f}/"
            f"{r['auroc']['error_behaviour']:.3f} "
            f"brier={r['brier']:.4f} ece={r['ece']:.4f} ({r['seconds']}s)",
            flush=True,
        )

    def linear_factory(emb: Array) -> FitFactory:
        return lambda l2: lambda tr: fit_encoder_head3(emb, Y, tr, seed=SEED, l2=l2)

    # Prior
    run_method("prior", lambda _c: lambda tr: fit_prior(Y, tr), [None], skip_calibration=True)
    # TF-IDF
    run_method(
        "tfidf",
        lambda C: lambda tr: fit_tfidf_logistic(texts, Y, tr, C=C, seed=SEED),
        list(TFIDF_C_CANDIDATES),
    )
    # Qwen3-Embedding frozen (cached from detector run: recompute via repo encoder)
    from wishrec.detector.encoder import embed_cached

    qwen = np.asarray(embed_cached(texts), dtype=np.float64)
    run_method(
        "qwen_linear",
        lambda l2: lambda tr: fit_encoder_head3(qwen, Y, tr, seed=SEED, l2=l2),
        list(ENCODER_L2_CANDIDATES),
    )
    # Qwen3 + MLP
    mlp_configs = [(h, d, w) for h in (128, 256) for d in (0.1, 0.3) for w in (0.01, 0.1)]
    run_method(
        "qwen_mlp",
        lambda cfg: fit_mlp_head_factory(
            qwen, Y, seed=SEED, hidden=cfg[0], dropout=cfg[1], wd=cfg[2]
        ),
        mlp_configs,
    )
    # Frozen encoder row reported in Table 3: EmbeddingGemma-2 (Apache-2.0, 768-d).
    # Qwen3-Embedding-0.6B is the row above; E5 frozen rows are omitted per request
    # (E5 appears only as the LoRA row in arch_study_lora.py / metrics_e5_base_v2_lora.json).
    gemma = np.asarray(
        encode_texts("google/embeddinggemma-2", texts, trust_remote_code=True), dtype=np.float64
    )
    run_method(
        "embeddinggemma2_linear",
        linear_factory(gemma),
        list(ENCODER_L2_CANDIDATES),
    )
    # E5-base-v2 frozen baseline (LoRA row: arch_study_lora.py / metrics_e5_base_v2_lora.json).
    e5 = np.asarray(encode_texts("intfloat/e5-base-v2", texts), dtype=np.float64)
    run_method(
        "e5_base_v2_linear",
        linear_factory(e5),
        list(ENCODER_L2_CANDIDATES),
    )
    # Save
    np.savez_compressed(OUT / "oof_probs_frozen.npz", **{"Y": Y, **oof})
    (OUT / "metrics_frozen.json").write_text(
        json.dumps(
            {"labels": LABELS3, "seed": SEED, "folds": FOLDS, "methods": results, "keys": keys},
            indent=1,
        )
    )
    print("wrote", OUT / "metrics_frozen.json", f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
