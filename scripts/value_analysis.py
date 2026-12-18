#!/usr/bin/env python3
"""Value prediction and learned question policy from single-category clarification outcomes.

Target: y[t,c] = pass@1(ask only c | t) - pass@1(H0 | t), i.e. the observed recovery gain from
asking one category.  Cross-fitted over the 100 pilot tasks (KFold, seed 20261121).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from wishrec.detector.constants import UTILITY  # noqa: E402
from wishrec.detector.data import load_records  # noqa: E402
from wishrec.smoothing import load_smoothing  # noqa: E402

ALL_CATS = ["signature_types", "examples", "constraints", "error_behaviour"]
SEED = 20261121
OUT = ROOT / "results/analysis/value-study"
OUT.mkdir(parents=True, exist_ok=True)


def task_pass(rows: list[dict[str, Any]], condition: str) -> dict[str, float]:
    """Mean pass rate per task for a condition, keeping only tasks with all 3 samples."""
    out: dict[str, list[bool]] = {}
    for r in rows:
        if r["condition"] != condition or r.get("api_error"):
            continue
        out.setdefault(r["task_key"], []).append(bool(r.get("pass")))
    return {k: float(np.mean(v)) for k, v in out.items() if len(v) == 3}


def main() -> None:
    """Fit value models cross-fitted over the pilot tasks and write the analysis outputs."""
    sc_dir = ROOT / "results/runs/r4-sc-37flash"
    manifest = json.loads((sc_dir / "manifest.json").read_text())
    keys = manifest["task_keys"]
    probs = manifest["detector_probabilities"]
    k_fixed = manifest["fixed_policy_k"]
    asked_fixed = manifest["fixed_policy_asked"]
    # SC pass rates
    if (sc_dir / "results.jsonl").exists():
        sc_rows = [json.loads(line) for line in (sc_dir / "results.jsonl").read_text().splitlines()]
    else:
        sc_rows = []
        for pth in (sc_dir / "units").glob("*/*/*.json"):
            d = json.loads(pth.read_text())
            sc_rows.append(
                {
                    k: d.get(k)
                    for k in (
                        "condition",
                        "task_key",
                        "sample_index",
                        "pass",
                        "pass_at_1",
                        "api_error",
                    )
                }
            )
    cond_of = {
        "SC_SIG": "signature_types",
        "SC_EX": "examples",
        "SC_CON": "constraints",
        "SC_ERR": "error_behaviour",
    }
    p_sc = {}
    for cond, cat in cond_of.items():
        p_sc[cat] = task_pass(sc_rows, cond)
    # H0 on the same generator (Gemini 3.7 Flash)
    h0_rows = [
        json.loads(line)
        for line in (ROOT / "results/runs/r3-vertex-3p7flash/results.jsonl")
        .read_text()
        .splitlines()
    ]
    p_h0 = task_pass(h0_rows, "H0")
    CATS = [c for c in ALL_CATS if len(p_sc[c]) == len(keys)]
    print("SC tasks complete:", {c: len(p_sc[c]) for c in ALL_CATS}, "| H0:", len(p_h0))
    print("categories used:", CATS)
    tasks = [k for k in keys if all(k in p_sc[c] and k in p_h0 for c in CATS)]
    print("tasks with all SC + H0:", len(tasks))
    det = {k: np.asarray(probs[k], dtype=float) for k in tasks}
    labels = manifest["labels"]
    col = {c: labels.index(c) for c in CATS}
    y = np.array([[p_sc[c][t] - p_h0[t] for c in CATS] for t in tasks])
    pdet = np.array([[det[t][col[c]] for c in CATS] for t in tasks])
    util = np.array([UTILITY[c] for c in CATS])[None, :].repeat(len(tasks), axis=0)
    h0_mean = float(np.mean([p_h0[t] for t in tasks]))
    print(
        "H0 mean:",
        round(h0_mean, 4),
        "| mean y per category:",
        {c: round(float(y[:, i].mean()), 4) for i, c in enumerate(CATS)},
    )
    print(
        "SC pass@1 per category:",
        {c: round(float(np.mean([p_sc[c][t] for t in tasks])), 4) for c in CATS},
    )
    # Wish embeddings (Qwen3-Embedding-0.6B, already used by the detector)
    from wishrec.detector.encoder import embed_cached

    pilot = load_records(split="pilot")
    art = load_smoothing(ROOT / "results/runs/r2b-pilot/smoothing/wishes.jsonl")
    art.apply_to_records(pilot, require_all=True)
    wish = {r["key"]: art.wish(r["key"]) for r in pilot}
    emb = np.asarray(embed_cached([wish[t] for t in tasks]), dtype=np.float64)

    # Feature builder for a task subset
    def features(task_idx: Sequence[int]) -> NDArray[np.float64]:
        rows = []
        for i in task_idx:
            for ci, c in enumerate(CATS):
                rows.append(
                    [
                        pdet[i, ci],
                        util[i, ci],
                        pdet[i, ci] * util[i, ci],
                        float(c == "signature_types"),
                        float(c == "examples"),
                        float(c == "constraints"),
                        float(c == "error_behaviour"),
                        float(np.mean(np.delete(pdet[i], ci))),
                        len(wish[tasks[i]].split()) / 50.0,
                    ]
                )
        return np.asarray(rows, dtype=float)

    outer = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(np.arange(len(tasks))))
    n = len(tasks)
    nc = len(CATS)
    preds = {}
    for name in [
        "presence",
        "utility",
        "presence_x_utility",
        "category_prior",
        "ridge_lowdim",
        "ridge_embed",
        "logistic_embed",
        "ranker",
        "oracle",
    ]:
        preds[name] = np.zeros((n, nc))

    # Baselines
    preds["presence"] = pdet.copy()
    preds["utility"] = util.copy()
    preds["presence_x_utility"] = pdet * util
    preds["oracle"] = y.copy()
    y_flat = y.reshape(-1)
    for fi, (tr, te) in enumerate(outer):
        # category prior: train mean per category
        preds["category_prior"][te] = y[tr].mean(axis=0)[None, :]
        # low-dimensional ridge, alpha by inner 4-fold CV
        Xtr, Xte = features(tr), features(te)

        def _cv_ridge(
            X: NDArray[np.float64],
            yy: NDArray[np.float64],
            alphas: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0),
            fold: int = fi,
        ) -> float:
            inner = list(KFold(4, shuffle=True, random_state=SEED + 50 + fold).split(X))
            best = None
            for a in alphas:
                errs = []
                for itr, ite in inner:
                    sc = StandardScaler().fit(X[itr])
                    m = Ridge(alpha=a).fit(sc.transform(X[itr]), yy[itr])
                    errs.append(float(np.mean((m.predict(sc.transform(X[ite])) - yy[ite]) ** 2)))
                score = float(np.mean(errs))
                if best is None or score < best[0]:
                    best = (score, a)
            return cast("tuple[float, float]", best)[1]

        a = _cv_ridge(Xtr, y[tr].reshape(-1))
        sc = StandardScaler().fit(Xtr)
        model = Ridge(alpha=a).fit(sc.transform(Xtr), y[tr].reshape(-1))
        preds["ridge_lowdim"][te] = model.predict(sc.transform(Xte)).reshape(len(te), nc)
        # embedding PCA(12) + lowdim
        pca = PCA(n_components=12, random_state=SEED).fit(emb[tr])
        Etr = pca.transform(emb[tr])
        Ete = pca.transform(emb[te])
        Xtr2 = np.hstack([Xtr, np.repeat(Etr, nc, axis=0)])
        Xte2 = np.hstack([Xte, np.repeat(Ete, nc, axis=0)])
        a2 = _cv_ridge(Xtr2, y[tr].reshape(-1))
        sc2 = StandardScaler().fit(Xtr2)
        model2 = Ridge(alpha=a2).fit(sc2.transform(Xtr2), y[tr].reshape(-1))
        preds["ridge_embed"][te] = model2.predict(sc2.transform(Xte2)).reshape(len(te), nc)
        # logistic on positive gain; C by inner CV log loss
        ztr = (y[tr].reshape(-1) > 0).astype(int)
        if ztr.min() == ztr.max():
            preds["logistic_embed"][te] = 0.5
        else:
            inner = list(KFold(4, shuffle=True, random_state=SEED + 80 + fi).split(Xtr2))
            best = None
            for C in (0.05, 0.2, 1.0, 5.0):
                ll = []
                for itr, ite in inner:
                    s_ = StandardScaler().fit(Xtr2[itr])
                    lg = LogisticRegression(C=C, max_iter=2000, random_state=SEED).fit(
                        s_.transform(Xtr2[itr]), ztr[itr]
                    )
                    pr = np.clip(lg.predict_proba(s_.transform(Xtr2[ite]))[:, 1], 1e-6, 1 - 1e-6)
                    ll.append(
                        float(-np.mean(ztr[ite] * np.log(pr) + (1 - ztr[ite]) * np.log(1 - pr)))
                    )
                score = float(np.mean(ll))
                if best is None or score < best[0]:
                    best = (score, C)
            lg = LogisticRegression(
                C=cast("tuple[float, float]", best)[1], max_iter=2000, random_state=SEED
            ).fit(sc2.transform(Xtr2), ztr)
            preds["logistic_embed"][te] = lg.predict_proba(sc2.transform(Xte2))[:, 1].reshape(
                len(te), nc
            )
        # pairwise ranker on feature differences; score(c) = w . x_c
        ppair_rows: list[Any] = []
        plabel_rows: list[int] = []
        for p_, i in enumerate(tr):
            for a_ in range(nc):
                for b_ in range(nc):
                    if a_ == b_:
                        continue
                    if abs(y[i, a_] - y[i, b_]) > 1e-9:
                        ppair_rows.append(Xtr2[p_ * nc + a_] - Xtr2[p_ * nc + b_])
                        plabel_rows.append(1 if y[i, a_] > y[i, b_] else 0)
        ppair = np.asarray(ppair_rows)
        plabel = np.asarray(plabel_rows)
        if len(plabel) >= 10 and plabel.min() != plabel.max():
            scp = StandardScaler().fit(ppair)
            inner = list(KFold(4, shuffle=True, random_state=SEED + 90 + fi).split(ppair))
            best = None
            for C in (0.05, 0.2, 1.0, 5.0):
                ll = []
                for itr, ite in inner:
                    s_ = StandardScaler().fit(ppair[itr])
                    rk = LogisticRegression(C=C, max_iter=2000, random_state=SEED).fit(
                        s_.transform(ppair[itr]), plabel[itr]
                    )
                    pr = np.clip(rk.predict_proba(s_.transform(ppair[ite]))[:, 1], 1e-6, 1 - 1e-6)
                    ll.append(
                        float(
                            -np.mean(plabel[ite] * np.log(pr) + (1 - plabel[ite]) * np.log(1 - pr))
                        )
                    )
                score = float(np.mean(ll))
                if best is None or score < best[0]:
                    best = (score, C)
            rk = LogisticRegression(
                C=cast("tuple[float, float]", best)[1], max_iter=2000, random_state=SEED
            ).fit(scp.transform(ppair), plabel)
            preds["ranker"][te] = rk.decision_function(scp.transform(Xte2)).reshape(len(te), nc)
        else:
            preds["ranker"][te] = preds["logistic_embed"][te]

    report: dict[str, Any] = {
        "tasks": len(tasks),
        "h0_mean": round(h0_mean, 4),
        "sc_pass_at_1": {c: round(float(np.mean([p_sc[c][t] for t in tasks])), 4) for c in CATS},
        "mean_gain": {c: round(float(y[:, i].mean()), 4) for i, c in enumerate(CATS)},
        "correlation_of_presence_with_gain": {},
        "models": {},
    }
    for name, pr in preds.items():
        if name == "oracle":
            continue
        pf = pr.reshape(-1)
        rho = float(spearmanr(pf, y_flat).statistic)
        # policy: top-k_t by predicted value
        chosen = []
        for i in range(n):
            order = np.argsort(-pr[i], kind="stable")
            chosen.append(order[: min(k_fixed[tasks[i]], len(CATS))])
        # observed gains of chosen categories
        gains = [float(np.mean([y[i, c] for c in chosen[i]])) for i in range(n)]
        top1 = [int(chosen[i][0]) for i in range(n)]
        best_cat = y.argmax(axis=1)
        regret = float(np.mean(y[np.arange(n), top1] - y[np.arange(n), best_cat]))
        nontied = [i for i in range(n) if y[i].max() - y[i].min() > 1e-9]
        hit_nontied = (
            float(np.mean([y[i, top1[i]] >= y[i].max() - 1e-9 for i in nontied]))
            if nontied
            else None
        )
        pair_ok = pair_n = 0
        for i in nontied:
            for a_ in range(nc):
                for b_ in range(nc):
                    if y[i, a_] > y[i, b_] + 1e-9:
                        pair_n += 1
                        pair_ok += int(pr[i, a_] > pr[i, b_])
        report["models"][name] = {
            "spearman": round(rho, 4),
            "mean_selected_gain": round(float(np.mean(gains)), 4),
            "top1_matches_observed_best": round(
                float(np.mean([y[i, top1[i]] >= y[i].max() - 1e-9 for i in range(n)])), 4
            ),
            "top1_hit_nontied": None if hit_nontied is None else round(hit_nontied, 4),
            "pairwise_acc_nontied": None if pair_n == 0 else round(pair_ok / pair_n, 4),
            "nontied_tasks": len(nontied),
            "mean_top1_regret": round(regret, 4),
            "policy_top1_sc_pass": round(
                float(np.mean([p_sc[CATS[top1[i]]][tasks[i]] for i in range(n)])), 4
            ),
            "mean_selected_sc_pass": round(
                float(
                    np.mean(
                        [np.mean([p_sc[CATS[c]][tasks[i]] for c in chosen[i]]) for i in range(n)]
                    )
                ),
                4,
            ),
            "chosen_category_counts": {
                c: int(sum(1 for cc in chosen for x in cc if CATS[x] == c)) for c in CATS
            },
            "top1_counts": {c: int(sum(1 for x in top1 if CATS[x] == c)) for c in CATS},
        }
        report["correlation_of_presence_with_gain"] = (
            report["correlation_of_presence_with_gain"] or {}
        )
    report["correlation_of_presence_with_gain"] = round(
        float(spearmanr(pdet.reshape(-1), y_flat).statistic), 4
    )
    report["per_category_presence_gain_rho"] = {
        c: round(float(spearmanr(pdet[:, i], y[:, i]).statistic), 4) for i, c in enumerate(CATS)
    }
    # fixed policy observed gains (its top-1 and full set) for reference
    fixed_top1 = [CATS.index(asked_fixed[i][0]) for i in range(n)]
    report["fixed_policy"] = {
        "mean_selected_gain": round(
            float(
                np.mean(
                    [
                        np.mean([y[i, CATS.index(c)] for c in asked_fixed[i] if c in CATS])
                        for i in range(n)
                    ]
                )
            ),
            4,
        ),
        "top1_matches_observed_best": round(
            float(np.mean([y[i, fixed_top1[i]] >= y[i].max() - 1e-9 for i in range(n)])), 4
        ),
        "mean_top1_regret": round(float(np.mean(y[np.arange(n), fixed_top1] - y.max(axis=1))), 4),
        "policy_top1_sc_pass": round(
            float(np.mean([p_sc[CATS[fixed_top1[i]]][tasks[i]] for i in range(n)])), 4
        ),
        "mean_selected_sc_pass": round(
            float(
                np.mean(
                    [
                        np.mean([p_sc[c][tasks[i]] for c in asked_fixed[i] if c in CATS])
                        for i in range(n)
                    ]
                )
            ),
            4,
        ),
        "top1_counts": {c: int(sum(1 for x in fixed_top1 if CATS[x] == c)) for c in CATS},
    }
    report["oracle_top1_sc_pass"] = round(
        float(np.mean([max(p_sc[c][t] for c in CATS) for t in tasks])), 4
    )
    # learned policy selections: logistic positive-gain value model (best OOF pairwise/top-1)
    for model_name, fname in [
        ("logistic_embed", "selections_P1.json"),
        ("ranker", "selections_P1_ranker.json"),
        ("ridge_embed", "selections_P1_ridge.json"),
    ]:
        pr = preds[model_name]
        selections = {}
        for i, t in enumerate(tasks):
            order_cats = [
                CATS[j] for j in np.argsort(-pr[i], kind="stable")[: min(k_fixed[t], len(CATS))]
            ]
            selections[t] = order_cats
        (OUT / fname).write_text(json.dumps(selections, indent=1, sort_keys=True))
    # agreement with the fixed H3 selection
    fixed_sets = {t: set(asked_fixed[i]) for i, t in enumerate(tasks)}
    for fname in ("selections_P1.json", "selections_P1_ranker.json", "selections_P1_ridge.json"):
        sel = json.loads((OUT / fname).read_text())
        same = sum(1 for t in tasks if set(sel[t]) == fixed_sets[t])
        print(fname, "same set as fixed:", same, "/100")
    (OUT / "value_results.json").write_text(json.dumps(report, indent=1))
    (OUT / "predictions.json").write_text(
        json.dumps(
            {
                "tasks": tasks,
                "categories": CATS,
                "y": y.tolist(),
                "pred": {k: v.tolist() for k, v in preds.items()},
                "fixed_asked": asked_fixed,
            },
            indent=1,
        )
    )
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
