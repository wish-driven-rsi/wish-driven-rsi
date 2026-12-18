"""Self-contained reproduction helpers for the three-label detector architecture study.

Reads colab/arch_inputs.json (500 smoothed train wishes + labels) and implements the same
protocol as the paper: KFold(5, shuffle, seed 20261121) outer folds, inner-fold selection and
Platt calibration for baselines and heads, and LoRA fine-tuning for encoders.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import KFold

LABELS3 = ("examples", "constraints", "error_behaviour")
SEED = 20261121
FOLDS = 5
INNER = 5
EPS = 1e-6


# ---------- calibration ----------
def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=np.float64), -60.0, 60.0)))


def fit_platt(probabilities, labels):
    y = np.asarray(labels, dtype=np.float64)
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    if pos == 0 or neg == 0:
        rate = (pos + 1.0) / (len(y) + 2.0)
        return {"slope": 0.0, "intercept": math.log(rate / (1 - rate)), "constant": True}
    z = _logit(probabilities)
    tp, tn = (pos + 1.0) / (pos + 2.0), 1.0 / (neg + 2.0)
    targets = np.where(y > 0, tp, tn)

    def obj(params):
        s, b = float(params[0]), float(params[1])
        p = np.clip(_sigmoid(s * z + b), EPS, 1.0 - EPS)
        return float(-np.mean(targets * np.log(p) + (1 - targets) * np.log(1 - p)) + 1e-6 * (s * s + b * b))

    r = minimize(obj, x0=np.array([1.0, 0.0]), method="L-BFGS-B", bounds=[(-20, 20), (-20, 20)])
    if not r.success or not np.all(np.isfinite(r.x)):
        return {"slope": 1.0, "intercept": 0.0, "constant": False}
    return {"slope": float(r.x[0]), "intercept": float(r.x[1]), "constant": False}


def apply_platt(p, params):
    if params.get("constant"):
        return np.full_like(np.asarray(p, dtype=np.float64), _sigmoid(params["intercept"]))
    return _sigmoid(params["slope"] * _logit(p) + params["intercept"])


def fit_calibrators(probs, Y):
    return [fit_platt(probs[:, i], Y[:, i]) for i in range(Y.shape[1])]


def apply_calibrators(probs, calibrators):
    out = np.zeros_like(np.asarray(probs, dtype=np.float64))
    for i, c in enumerate(calibrators):
        out[:, i] = apply_platt(probs[:, i], c)
    return out


# ---------- metrics ----------
def ece(labels, probs, bins=10):
    y = np.asarray(labels).reshape(-1)
    p = np.asarray(probs, dtype=float).reshape(-1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi) if i < bins - 1 else (p >= lo) & (p <= hi)
        if m.sum():
            total += m.sum() / len(p) * abs(y[m].mean() - p[m].mean())
    return float(total)


def metrics(Y, probs):
    pred = (np.asarray(probs) >= 0.5).astype(int)
    f1 = {lab: float(f1_score(Y[:, i], pred[:, i], zero_division=0)) for i, lab in enumerate(LABELS3)}
    auc = {lab: float(roc_auc_score(Y[:, i], np.asarray(probs)[:, i])) if 0 < Y[:, i].sum() < len(Y) else None for i, lab in enumerate(LABELS3)}
    macro3 = float(np.mean(list(f1.values())))
    return {"macro_f1_3": round(macro3, 6), "macro_f1_5": round(0.4 + 0.6 * macro3, 6),
            "f1": {k: round(v, 6) for k, v in f1.items()},
            "auroc": {k: (None if v is None else round(v, 6)) for k, v in auc.items()},
            "brier": round(float(np.mean((np.asarray(probs) - Y) ** 2)), 6),
            "ece": round(ece(Y, probs), 6)}


def oof_prior_raw(Y):
    """Fold-wise base-rate predictor without calibration (as in Table 3's Prior row)."""
    n = len(Y)
    prob = np.zeros_like(np.asarray(Y, dtype=float))
    for tr, te in KFold(FOLDS, shuffle=True, random_state=SEED).split(np.arange(n)):
        prob[te] = np.asarray(Y, dtype=float)[tr].mean(axis=0)
    return metrics(Y, prob), prob


# ---------- baselines and heads ----------
def fit_prior(Y, train_idx):
    rates = np.asarray(Y, float)[train_idx].mean(axis=0)
    return lambda idx: np.broadcast_to(rates, (len(idx), len(rates))).copy(), {}


def fit_tfidf(texts, Y, train_idx, C):
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
    Xtr = vec.fit_transform([texts[i] for i in train_idx])
    models, consts = [], []
    for i in range(Y.shape[1]):
        y = Y[train_idx, i]
        if y.min() == y.max():
            models.append(None); consts.append(float((y.sum() + 1) / (len(y) + 2)))
        else:
            models.append(LogisticRegression(C=C, max_iter=2000, solver="lbfgs", random_state=SEED).fit(Xtr, y))
            consts.append(None)

    def predict(idx):
        X = vec.transform([texts[i] for i in idx])
        cols = []
        for m, c in zip(models, consts):
            cols.append(np.full(X.shape[0], c) if m is None else m.predict_proba(X)[:, 1])
        return np.column_stack(cols)

    return predict, {}


def fit_linear(emb, Y, train_idx, l2=0.1, epochs=600, lr=0.01):
    X = np.asarray(emb)[train_idx]
    y = np.asarray(Y)[train_idx]
    mean, scale = X.mean(0), X.std(0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    model = torch.nn.Linear(X.shape[1], Y.shape[1])
    with torch.no_grad():
        base = np.clip(y.mean(0), 1e-3, 1 - 1e-3)
        model.bias.copy_(torch.tensor(np.log(base / (1 - base)), dtype=torch.float32))
        model.weight.zero_()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    Xt = torch.tensor((X - mean) / scale, dtype=torch.float32)
    Yt = torch.tensor(y, dtype=torch.float32)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(Xt), Yt)
        if l2:
            loss = loss + 0.5 * float(l2) * (model.weight * model.weight).sum()
        loss.backward()
        opt.step()
    w = model.weight.detach().numpy().astype(float)
    b = model.bias.detach().numpy().astype(float)
    for i in range(Y.shape[1]):
        if y[:, i].min() == y[:, i].max():
            w[i] = 0.0
            b[i] = math.log(((y[:, i].sum() + 1) / (len(y) + 2)) / (1 - (y[:, i].sum() + 1) / (len(y) + 2)))

    def predict(idx):
        z = ((np.asarray(emb)[idx] - mean) / scale) @ w.T + b
        return _sigmoid(z)

    return predict, {}


def fit_mlp(emb, Y, train_idx, hidden, dropout, wd, epochs=600, lr=0.01):
    X = np.asarray(emb, float)[train_idx]
    y = np.asarray(Y, float)[train_idx]
    mean, scale = X.mean(0), X.std(0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    model = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.GELU(), torch.nn.Dropout(dropout), torch.nn.Linear(hidden, Y.shape[1]))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.tensor((X - mean) / scale, dtype=torch.float32)
    Yt = torch.tensor(y, dtype=torch.float32)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(Xt), Yt)
        loss.backward()
        opt.step()
    model.eval()

    def predict(idx):
        with torch.no_grad():
            z = torch.tensor((np.asarray(emb)[idx] - mean) / scale, dtype=torch.float32)
            return torch.sigmoid(model(z)).numpy().astype(float)

    return predict, {}


def inner_select(fit_factory, candidates, Y, train_idx, seed, inner_folds=INNER):
    tr = np.asarray(train_idx)
    inner = KFold(inner_folds, shuffle=True, random_state=seed + 1)
    probs = {c: np.zeros((len(tr), Y.shape[1])) for c in candidates}
    for itr, ite in inner.split(np.arange(len(tr))):
        for c in candidates:
            pred, _ = fit_factory(c)(tr[itr])
            probs[c][ite] = pred(tr[ite])
    scores = {c: float(np.mean((probs[c] - Y[tr]) ** 2)) for c in candidates}
    best = min(candidates, key=lambda c: scores[c])
    cal = fit_calibrators(probs[best], Y[tr])
    pred, _ = fit_factory(best)(tr)
    return lambda idx: apply_calibrators(pred(np.asarray(idx)), cal), best


def oof_method(texts, emb, Y, fit_factory, candidates, *, name, inner_folds=INNER):
    n = len(texts)
    outer = list(KFold(FOLDS, shuffle=True, random_state=SEED).split(np.arange(n)))
    prob = np.zeros((n, Y.shape[1]))
    chosen = []
    for fi, (tr, te) in enumerate(outer):
        cal, best = inner_select(fit_factory, candidates, Y, tr, SEED + fi, inner_folds=inner_folds)
        prob[te] = cal(te)
        chosen.append(best)
    return metrics(Y, prob), prob, chosen


# ---------- LoRA ----------
def lora_oof(name, texts, Y, *, target_modules, pool="cls", epochs=2, inner_folds=2, batch=32,
             max_len=64, trust_remote_code=False, dtype=torch.float32, device=None, r=8, alpha=16,
             dropout=0.1, lr=3e-4, head_lr=1e-3, wd=0.01):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=trust_remote_code)
    if tok.padding_side != "right":
        tok.padding_side = "right"

    def train_predict(tr, ev, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        base = AutoModel.from_pretrained(name, trust_remote_code=trust_remote_code, dtype=dtype)
        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=target_modules, bias="none")
        model = get_peft_model(base, cfg)
        hidden = (getattr(model.config, "hidden_size", None)
                  or getattr(getattr(model.config, "text_config", None), "embedding_dim", None)
                  or getattr(getattr(model.config, "text_config", None), "hidden_size", None) or 768)
        head = torch.nn.Linear(hidden, Y.shape[1]).to(dtype=dtype)
        model.to(device); head.to(device)
        params = [p for n_, p in model.named_parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params": params, "lr": lr}, {"params": list(head.parameters()), "lr": head_lr}], weight_decay=wd)
        model.train()
        rng = np.random.default_rng(seed)
        tr = np.asarray(tr)
        for _ in range(epochs):
            order = rng.permutation(len(tr))
            for start in range(0, len(tr), batch):
                idx = tr[order[start:start + batch]]
                enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
                ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
                out = model(input_ids=ids, attention_mask=mask)
                h = out.last_hidden_state
                if pool == "last":
                    pos = mask.sum(1) - 1
                    pooled = h[torch.arange(h.size(0)), pos]
                elif pool == "cls":
                    pooled = h[:, 0]
                else:
                    pooled = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
                logits = head(pooled.to(head.weight.dtype)).float()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor(Y[idx], dtype=torch.float32, device=device))
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval(); head.eval()
        out_probs = []
        with torch.no_grad():
            for start in range(0, len(ev), 32):
                idx = np.asarray(ev)[start:start + 32]
                enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
                out = model(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device))
                h = out.last_hidden_state; mask = enc["attention_mask"].to(device)
                if pool == "last":
                    pos = mask.sum(1) - 1
                    pooled = h[torch.arange(h.size(0)), pos]
                elif pool == "cls":
                    pooled = h[:, 0]
                else:
                    pooled = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
                logits = head(pooled.to(head.weight.dtype)).float()
                out_probs.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(out_probs).astype(float)

    n = len(texts)
    outer = list(KFold(FOLDS, shuffle=True, random_state=SEED).split(np.arange(n)))
    prob = np.zeros((n, Y.shape[1]))
    for fi, (tr, te) in enumerate(outer):
        inner = KFold(inner_folds, shuffle=True, random_state=SEED + fi + 1)
        inner_oof = np.zeros((len(tr), Y.shape[1]))
        for ii, (itr, ite) in enumerate(inner.split(np.arange(len(tr)))):
            inner_oof[ite] = train_predict(tr[itr], tr[ite], SEED + 100 * fi + ii)
        cal = fit_calibrators(inner_oof, Y[tr])
        raw = train_predict(tr, te, SEED + 100 * fi + 99)
        prob[te] = apply_calibrators(raw, cal)
        print(f"  {name}: fold {fi} done", flush=True)
    return metrics(Y, prob), prob


def load_inputs(path):
    d = json.loads(Path(path).read_text())
    return d["texts"], np.asarray(d["y"], dtype=float)


def encode(name, texts, trust_remote_code=False):
    from sentence_transformers import SentenceTransformer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st = SentenceTransformer(name, device=dev, trust_remote_code=trust_remote_code)
    return np.asarray(st.encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=float)
