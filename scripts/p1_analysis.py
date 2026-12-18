#!/usr/bin/env python3
"""Evaluate the learned-policy run P1 against fixed conditions on Gemini 3.7 Flash."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/analysis/value-study"
COND = {
    "B1": "r3-vertex-3p7flash",
    "H0": "r3-vertex-3p7flash",
    "H1": "r3-vertex-3p7flash",
    "H2": "r3-vertex-3p7flash",
    "H3": "r3-vertex-3p7flash",
    "H4": "r3-vertex-3p7flash",
    "B2": "r3-vertex-3p7flash",
    "B3": "r3-vertex-3p7flash",
    "DISCARD": "r3-vertex-3p7flash",
}


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    """Load non-error result rows from a JSONL file."""
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r.get("api_error"):
            continue
        rows.append(r)
    return rows


def main() -> None:
    """Compare P1 pass@1 against fixed conditions and write the result JSON."""
    rows = load_rows(ROOT / "results/runs/r4-p1-37flash/results.jsonl")
    rows = [r for r in rows if r.get("condition") == "P1" and r.get("status") != "error"]

    # task means
    def task_means(rs: list[dict[str, Any]], cond: str | None = None) -> dict[str, float]:
        m: dict[str, list[bool]] = {}
        for r in rs:
            if cond is not None and r.get("condition") != cond:
                continue
            m.setdefault(r["task_key"], []).append(bool(r.get("pass")))
        return {k: float(np.mean(v)) for k, v in m.items() if len(v) == 3}

    p1 = task_means(rows)
    print("P1 clean units:", len(rows), "| tasks with 3 samples:", len(p1))
    base = {}
    for cond in ("B1", "H0", "H1", "H2", "H3", "H4"):
        rs = load_rows(ROOT / "results/runs/r3-vertex-3p7flash/results.jsonl")
        base[cond] = task_means(rs, cond)
    keys = sorted(set(p1) & set(base["H3"]))
    print("paired tasks:", len(keys))
    rng = np.random.default_rng(20261121)
    idx = rng.integers(0, len(keys), size=(2000, len(keys)))
    out: dict[str, Any] = {
        "tasks": len(keys),
        "samples_per_task": 3,
        "p1_pass_at_1": round(float(np.mean([p1[k] for k in keys])), 4),
        "conditions_on_37flash": {
            c: round(float(np.mean([base[c][k] for k in keys])), 4) for c in base
        },
        "paired_diffs": {},
    }
    for c in ("B1", "H0", "H1", "H2", "H3", "H4"):
        d = np.array([p1[k] - base[c][k] for k in keys])
        lo, hi = np.quantile(d[idx].mean(axis=1), [0.025, 0.975])
        out["paired_diffs"][f"P1-{c}"] = {
            "diff": round(float(d.mean()), 4),
            "ci_low": round(float(lo), 4),
            "ci_high": round(float(hi), 4),
        }
    out["h3_minus_h0"] = None
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "p1_result.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
