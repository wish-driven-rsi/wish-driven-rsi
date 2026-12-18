#!/usr/bin/env python3
"""Prototype learned critic / selector over harness variants (for H5).

Treats the nine pilot conditions as harness variants.  A critic predicts pass from wish
features and variant descriptors; cross-fitted over the 100 pilot tasks.  This is the
learned edit-selector component proposed for H5, tested on existing variant outcomes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from wishrec.detector.data import load_records  # noqa: E402
from wishrec.smoothing import load_smoothing  # noqa: E402

SEED = 20261121
OUT = ROOT / "results/analysis/critic-h5"
OUT.mkdir(parents=True, exist_ok=True)
CONDS = ["B1", "H0", "H1", "H2", "H3", "H4", "B2", "B3", "DISCARD"]
# descriptor columns: full_spec, tests_first, generic_q, targeted_q, answers, repair,
# siblings, direct, withheld, questions, five_samples, one_call
DESC = {
    "B1": [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "H0": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "H1": [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "H2": [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0],
    "H3": [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0],
    "H4": [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    "B2": [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0],
    "B3": [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1],
    "DISCARD": [0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0],
}


def main() -> None:
    """Cross-fit the critic over pilot tasks and write the result files."""
    run = sys.argv[1] if len(sys.argv) > 1 else "r3-vertex-3p8flash"
    rows = [
        json.loads(line)
        for line in (ROOT / f"results/runs/{run}/results.jsonl").read_text().splitlines()
    ]
    rows = [r for r in rows if not r.get("api_error")]
    tasks = sorted({r["task_key"] for r in rows})
    # task-condition pass rate
    M = np.zeros((len(tasks), len(CONDS)))
    idx = {t: i for i, t in enumerate(tasks)}
    for r in rows:
        M[idx[r["task_key"]], CONDS.index(r["condition"])] += float(r["pass"])
    M /= 3.0
    # wish embedding: Qwen3-Embedding-0.6B (the detector's encoder, CPU cache)
    pilot = load_records(split="pilot")
    art = load_smoothing(ROOT / "results/runs/r2b-pilot/smoothing/wishes.jsonl")
    art.apply_to_records(pilot, require_all=True)
    wish = {r["key"]: art.wish(r["key"]) for r in pilot}
    from wishrec.detector.encoder import embed_cached

    emb = np.asarray(embed_cached([wish[t] for t in tasks]), dtype=np.float64)
    D = np.asarray([DESC[c] for c in CONDS], dtype=float)  # 9 x 12

    def build(
        task_idx: npt.NDArray[np.intp], cond_idx: npt.NDArray[np.intp], mode: str
    ) -> npt.NDArray[np.float64]:
        xs: list[npt.NDArray[np.float64]] = []
        for i in task_idx:
            for j in cond_idx:
                parts = [D[j]]
                if mode in ("task", "full"):
                    parts.append(emb[i])
                if mode == "full":
                    parts.append(np.outer(emb[i], D[j]).reshape(-1) * 0.0)  # reserved
                xs.append(np.concatenate(parts))
        return np.asarray(xs)

    outer = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(np.arange(len(tasks))))
    result: dict[str, Any] = {"run": run, "conditions": CONDS, "models": {}}
    for mode in ("variant", "task", "full"):
        pred = np.zeros_like(M)
        for tr, te in outer:
            cidx = np.arange(len(CONDS))
            Xtr, Xte = build(tr, cidx, mode), build(te, cidx, mode)
            ytr = M[tr].reshape(-1)
            if mode == "task":
                # task-only cannot distinguish variants; add variant id via one-hot to be fair
                pass
            sc = StandardScaler().fit(Xtr)
            model = Ridge(alpha=10.0).fit(sc.transform(Xtr), ytr)
            pred[te] = np.clip(model.predict(sc.transform(Xte)).reshape(len(te), len(CONDS)), 0, 1)
        # evaluate on held-out folds (OOF)
        obs_means = M.mean(axis=0)
        pred_means = pred.mean(axis=0)
        cond_rho = float(spearmanr(pred_means, obs_means).statistic)
        task_rhos = [float(spearmanr(pred[i], M[i]).statistic) for i in range(len(tasks))]
        task_rhos = [r for r in task_rhos if not np.isnan(r)]
        # per-task selection: pick condition with max predicted pass
        pick = pred.argmax(axis=1)
        realized = [M[i, pick[i]] for i in range(len(tasks))]
        best = M.max(axis=1)
        # compare to always-H3 and always-H0 and oracle-per-task
        result["models"][mode] = {
            "condition_mean_spearman": round(cond_rho, 4),
            "task_condition_rank_spearman_mean": round(float(np.mean(task_rhos)), 4),
            "predicted_condition_means": {
                c: round(float(pred_means[j]), 4) for j, c in enumerate(CONDS)
            },
            "observed_condition_means": {
                c: round(float(obs_means[j]), 4) for j, c in enumerate(CONDS)
            },
            "critic_selected_realized_pass": round(float(np.mean(realized)), 4),
            "oracle_per_task_pass": round(float(best.mean()), 4),
            "always_H3": round(float(M[:, CONDS.index("H3")].mean()), 4),
            "always_H0": round(float(M[:, CONDS.index("H0")].mean()), 4),
            "selected_counts": {c: int((pick == j).sum()) for j, c in enumerate(CONDS)},
        }
        print(mode, result["models"][mode], flush=True)
    (OUT / f"critic_{run}.json").write_text(json.dumps(result, indent=1))
    (OUT / f"critic_{run}.md").write_text(
        "# Learned critic over harness variants\n\n```json\n"
        + json.dumps(result, indent=1)
        + "\n```\n"
    )


if __name__ == "__main__":
    main()
