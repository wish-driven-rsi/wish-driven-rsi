#!/usr/bin/env python3
"""LoRA fine-tuned encoder rows for the three-label detector architecture study.

An encoder (E5-base-v2 by default) is fine-tuned with LoRA on the 500 smoothed train wishes
using the same outer folds and inner-fold Platt calibration as the frozen rows. The
classification head is a linear layer on the pooled representation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from peft import LoraConfig, get_peft_model
from sklearn.model_selection import KFold
from transformers import AutoModel, AutoTokenizer

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

import arch_study_frozen as frozen  # noqa: E402

from wishrec.detector.calibration import apply_calibrators, fit_calibrators  # noqa: E402
from wishrec.detector.constants import LABELS as LABELS5  # noqa: E402
from wishrec.detector.data import train_dataset  # noqa: E402


def train_predict(
    name: str,
    texts: Sequence[str],
    Y: npt.NDArray[Any],
    train_idx: Sequence[int] | npt.NDArray[Any],
    eval_idx: Sequence[int] | npt.NDArray[Any],
    *,
    seed: int,
    epochs: int = 2,
    batch: int = 16,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.1,
    lr: float = 3e-4,
    head_lr: float = 1e-3,
    wd: float = 0.01,
    max_len: int = 128,
    tok: Callable[..., Any] | None = None,
    pool: str = "cls",
    trust_remote_code: bool = False,
) -> npt.NDArray[np.float64]:
    """Train a fresh LoRA adapter + linear head on train_idx and return eval probabilities."""
    if tok is None:
        raise ValueError("a tokenizer is required")
    torch.manual_seed(seed)
    np.random.seed(seed)
    base = AutoModel.from_pretrained(name, trust_remote_code=trust_remote_code)
    cfg = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules="all-linear", bias="none"
    )
    model = get_peft_model(base, cfg)
    model.train()
    hidden = (
        getattr(model.config, "hidden_size", None)
        or getattr(getattr(model.config, "text_config", None), "hidden_size", None)
        or 768
    )
    head = torch.nn.Linear(hidden, Y.shape[1])
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(dev)
    head.to(dev)
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": lr}, {"params": list(head.parameters()), "lr": head_lr}],
        weight_decay=wd,
    )
    tr = np.asarray(train_idx)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(tr))
        for start in range(0, len(tr), batch):
            idx = tr[order[start : start + batch]]
            enc = tok(
                [texts[i] for i in idx],
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            x = enc["input_ids"].to(dev)
            m = enc["attention_mask"].to(dev)
            y = torch.tensor(Y[idx], dtype=torch.float32, device=dev)
            out = model(input_ids=x, attention_mask=m)
            h = out.last_hidden_state
            pooled = h.mean(dim=1) if pool == "mean" else h[:, 0]
            logits = head(pooled)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    head.eval()
    ev = np.asarray(eval_idx)
    probs = []
    with torch.no_grad():
        for start in range(0, len(ev), 32):
            idx = ev[start : start + 32]
            enc = tok(
                [texts[i] for i in idx],
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            x = enc["input_ids"].to(dev)
            m = enc["attention_mask"].to(dev)
            out = model(input_ids=x, attention_mask=m)
            h = out.last_hidden_state
            pooled = h.mean(dim=1) if pool == "mean" else h[:, 0]
            logits = head(pooled)
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0).astype(np.float64)


def main() -> None:
    """Run the LoRA fine-tuning cross-validation and write metrics/OOF files."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="intfloat/e5-base-v2")
    ap.add_argument("--slug", default="modernbert_base_lora")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--inner-folds", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--pool", choices=["cls", "mean"], default="cls")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    data = train_dataset(smoothing_path=ROOT / "results/runs/r2b-pilot/smoothing/wishes.jsonl")
    texts = data["texts"]
    Y = np.asarray(data["labels"], dtype=np.float64)[:, [LABELS5.index(k) for k in frozen.LABELS3]]
    n = len(texts)
    tok = AutoTokenizer.from_pretrained(args.encoder, trust_remote_code=args.trust_remote_code)
    kfold = KFold(n_splits=frozen.FOLDS, shuffle=True, random_state=frozen.SEED)
    outer = list(kfold.split(np.arange(n)))
    prob = np.zeros((n, 3))
    folds = []
    for fi, (tr, te) in enumerate(outer):
        inner = KFold(n_splits=args.inner_folds, shuffle=True, random_state=frozen.SEED + fi + 1)
        inner_oof = np.zeros((len(tr), 3))
        for ii, (itr, ite) in enumerate(inner.split(np.arange(len(tr)))):
            inner_oof[ite] = train_predict(
                args.encoder,
                texts,
                Y,
                tr[itr],
                tr[ite],
                seed=frozen.SEED + 100 * fi + ii,
                epochs=args.epochs,
                tok=tok,
                pool=args.pool,
                trust_remote_code=args.trust_remote_code,
            )
        cal = fit_calibrators(inner_oof, Y[tr], label_names=frozen.LABELS3)
        raw = train_predict(
            args.encoder,
            texts,
            Y,
            tr,
            te,
            seed=frozen.SEED + 100 * fi + 99,
            epochs=args.epochs,
            tok=tok,
            pool=args.pool,
            trust_remote_code=args.trust_remote_code,
        )
        prob[te] = apply_calibrators(raw, cal)
        folds.append({"fold": fi, "seconds": round(time.time() - t0, 1)})
        print(f"fold {fi} done ({time.time() - t0:.0f}s)", flush=True)
    m = frozen.metrics_from_oof(Y, prob)
    m["seconds"] = round(time.time() - t0, 1)
    m["folds"] = folds
    m["config"] = {
        "encoder": args.encoder,
        "epochs": args.epochs,
        "inner_folds": args.inner_folds,
        "max_len": args.max_len,
        "lora_r": 8,
        "lora_alpha": 16,
        "lr": 3e-4,
        "head_lr": 1e-3,
        "batch": 16,
    }
    out = frozen.OUT / f"metrics_{args.slug}.json"
    out.write_text(json.dumps({"labels": frozen.LABELS3, "methods": {args.slug: m}}, indent=1))
    arrays: dict[str, Any] = {"Y": Y, args.slug: prob}
    np.savez_compressed(frozen.OUT / f"oof_probs_{args.slug}.npz", **arrays)
    print(
        f"{args.slug}: macro3={m['macro_f1_3']:.3f} auc ex/cons/err="
        f"{m['auroc']['examples']:.3f}/{m['auroc']['constraints']:.3f}/"
        f"{m['auroc']['error_behaviour']:.3f} "
        f"brier={m['brier']:.4f} ece={m['ece']:.4f} ({m['seconds']}s)"
    )


if __name__ == "__main__":
    main()
