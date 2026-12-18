#!/usr/bin/env python3
"""Verify the superset report against the committed raw artifacts.

Checks: Table 1 (pass@1 across r3/r4/r5/Gemini), Table 2 (paired contrasts), Table 3
(R2b architecture study), Table 4 (value predictors), the v2 detector numbers and the
body/back-matter boundary of paper/main.pdf.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/runs"
TEX = (ROOT / "paper/main.tex").read_text()
ARCH = (ROOT / "paper/tables_arch.tex").read_text()
VAL = (ROOT / "paper/tables_value.tex").read_text()
COND = (ROOT / "paper/tables_conditions.tex").read_text()


def check(ok: bool, msg: str) -> None:
    """Raise ValueError with ``msg`` when ``ok`` is false."""
    if not ok:
        raise ValueError(msg)


def load(run: str) -> list[dict[str, Any]]:
    """Load all result rows of a run directory."""
    return [
        json.loads(line)
        for line in (R / run / "results.jsonl").read_text().splitlines()
        if line.strip()
    ]


def task_means(
    rows: list[dict[str, Any]], cond: str, key: str = "pass", zero_cap: bool = False
) -> dict[str, float]:
    """Per-task mean of a boolean outcome for one condition."""
    m: dict[str, list[bool]] = {}
    for r in rows:
        if r["condition"] != cond:
            continue
        v = bool(r.get(key, r.get("pass")))
        if zero_cap and any(r.get(f) for f in ("context_cap_hit", "turn_cap_hit")):
            v = False
        m.setdefault(r["task_key"], []).append(v)
    return {k: float(np.mean(v)) for k, v in m.items()}


def rate(rows: list[dict[str, Any]], cond: str, key: str = "pass", zero_cap: bool = False) -> float:
    """Mean task-level pass rate in percent."""
    return 100 * float(np.mean(list(task_means(rows, cond, key=key, zero_cap=zero_cap).values())))


def boot(
    rows: list[dict[str, Any]],
    a: str,
    b: str,
    seed: int = 20261121,
    n: int = 2000,
    key: str = "pass",
    zero_cap: bool = False,
) -> tuple[float, float, float]:
    """Paired bootstrap difference (a - b) with 95% CI, in percent."""
    ma, mb = task_means(rows, a, key, zero_cap), task_means(rows, b, key, zero_cap)
    t = sorted(set(ma) & set(mb))
    idx = np.random.default_rng(seed).integers(0, len(t), size=(n, len(t)))
    d = np.array([ma[k] - mb[k] for k in t])
    lo, hi = np.quantile(d[idx].mean(axis=1), [0.025, 0.975])
    return round(100 * d.mean(), 1), round(100 * lo, 1), round(100 * hi, 1)


def main() -> None:
    """Run every report check and print a JSON status summary."""
    r3, r4, r5, gem = (
        load("r3-pilot"),
        load("r4-heldout"),
        load("r5-qwen14b"),
        load("r3-vertex-3p8flash"),
    )
    # Table 1: parse condition rows and compare to computed pass@1.
    rows = re.findall(
        r"^\s*(B1|H0|H1|H2|H3|H4|B2|B3|H3\$\^\{?-\}?\$)\s*&.*?&\s*([\d.]+)\s*&\s*([\d.]+|--)\s*&\s*([\d.]+|--)\s*&\s*([\d.]+)\s*\\\\",
        COND,
        re.MULTILINE,
    )
    check(len(rows) == 9, f"Table 1 parsed {len(rows)} rows")

    def mean_pass_at_1(rows_: list[dict[str, Any]], cond: str) -> float:
        return 100 * float(
            np.mean(
                [r["pass_at_1"] for r in rows_ if r["condition"] == cond and not r.get("api_error")]
            )
        )

    exp1: dict[str, tuple[Any, ...]] = {}
    for c, _key in [
        ("B1", "B1"),
        ("H0", "H0"),
        ("H1", "H1"),
        ("H2", "H2"),
        ("H3", "H3"),
        ("H4", "H4"),
        ("B3", "B3"),
    ]:
        exp1[c] = (round(rate(r3, c), 1), None, None, round(rate(gem, c), 1))
    exp1["B2"] = (
        round(mean_pass_at_1(r3, "B2"), 1),
        None,
        None,
        round(mean_pass_at_1(gem, "B2"), 1),
    )
    exp1["B2"] = (exp1["B2"][0], None, None, exp1["B2"][3])
    for c, _run in [("B1", "r4"), ("H0", "r4"), ("H2", "r4"), ("H3", "r4")]:
        v = round(rate(r4, c, key="pass_at_1", zero_cap=True), 1)
        exp1[c] = (exp1[c][0], v, exp1[c][2], exp1[c][3])
    v = round(rate(r4, "DISCARD", key="pass_at_1", zero_cap=True), 1)
    exp1["H3^-"] = (round(rate(r3, "DISCARD"), 1), v, None, round(rate(gem, "DISCARD"), 1))
    for c, _run in [("B1", "r5"), ("H0", "r5"), ("H2", "r5"), ("H3", "r5")]:
        exp1[c] = (exp1[c][0], exp1[c][1], round(rate(r5, c), 1), exp1[c][3])
    exp1["H3^-"] = (
        exp1["H3^-"][0],
        exp1["H3^-"][1],
        round(rate(r5, "DISCARD"), 1),
        exp1["H3^-"][3],
    )
    for cond, a, b, c, d in rows:
        key = "H3^-" if cond.startswith("H3$") else cond
        want = exp1[key]
        got = tuple(None if x == "--" else float(x) for x in (a, b, c, d))
        for idx, (g, w) in enumerate(zip(got, want, strict=False)):
            if w is None:
                check(g is None, f"Table 1 {key} col {idx}: expected --, got {g}")
            else:
                check(g is not None and abs(g - w) < 0.06, f"Table 1 {key} col {idx}: {g} vs {w}")

    # B2's any-of-five rate (caption) is the pass rate over 5 direct samples; the table row
    # uses pass_at_1 (first sample).
    check(
        abs(rate(r3, "B2") - 55.7) < 0.06 and abs(rate(gem, "B2") - 80.7) < 0.06, "B2 any-of-five"
    )
    check("55.7" in COND and "80.7" in COND, "B2 any-of-five text")

    # Table 2: parse contrast rows from tables_conditions.tex (second table).
    t2 = COND[COND.find("tab:contrasts") - 4000 :]
    crows = re.findall(
        r"^\s*(B1\$-\$H0|H3\$-\$H0|H2\$-\$H0|H3\$-\$H3\$\^\{?-\}?\$|H3\$-\$H2)\s*&(.*?)\\\\",
        t2,
        re.MULTILINE | re.DOTALL,
    )
    check(len(crows) == 5, f"Table 2 parsed {len(crows)} rows")

    def nums(cell: str) -> tuple[float, float, float]:
        m = re.search(
            r"([+-]?[\d.]+)(?:\^\\dagger)?\$?\s*\[\$?([+-]?[\d.]+)\$?,\s*\$?([+-]?[\d.]+)\$?\]",
            cell,
        )
        if m is None:
            raise ValueError(f"cannot parse contrast cell: {cell[:80]}")
        return float(m.group(1)), float(m.group(2)), float(m.group(3))

    exp = {
        ("B1-H0", "r3"): boot(r3, "B1", "H0"),
        ("B1-H0", "r4"): boot(r4, "B1", "H0", key="pass_at_1", zero_cap=True),
        ("B1-H0", "r5"): boot(r5, "B1", "H0"),
        ("B1-H0", "gem"): boot(gem, "B1", "H0"),
        ("H3-H0", "r3"): boot(r3, "H3", "H0"),
        ("H3-H0", "r4"): boot(r4, "H3", "H0", key="pass_at_1", zero_cap=True),
        ("H3-H0", "r5"): boot(r5, "H3", "H0"),
        ("H3-H0", "gem"): boot(gem, "H3", "H0"),
        ("H2-H0", "r3"): boot(r3, "H2", "H0"),
        ("H2-H0", "r4"): boot(r4, "H2", "H0", key="pass_at_1", zero_cap=True),
        ("H2-H0", "r5"): boot(r5, "H2", "H0"),
        ("H2-H0", "gem"): boot(gem, "H2", "H0"),
        ("H3-H3--", "r3"): boot(r3, "H3", "DISCARD"),
        ("H3-H3--", "r4"): boot(r4, "H3", "DISCARD", key="pass_at_1", zero_cap=True),
        ("H3-H3--", "r5"): boot(r5, "H3", "DISCARD"),
        ("H3-H3--", "gem"): boot(gem, "H3", "DISCARD"),
        ("H3-H2", "r3"): boot(r3, "H3", "H2"),
        ("H3-H2", "r4"): boot(r4, "H3", "H2", key="pass_at_1", zero_cap=True),
        ("H3-H2", "r5"): boot(r5, "H3", "H2"),
        ("H3-H2", "gem"): boot(gem, "H3", "H2"),
    }
    for name, cells in crows:
        if name.startswith("H3$-$H3"):
            key = "H3-H3--"
        elif name.startswith("H3$-$H0"):
            key = "H3-H0"
        elif name.startswith("H2$-$H0"):
            key = "H2-H0"
        elif name.startswith("H3$-$H2"):
            key = "H3-H2"
        else:
            key = "B1-H0"
        parts = [c for c in cells.split("&") if c.strip()]
        check(len(parts) == 4, f"Table 2 {key}: {len(parts)} cells")
        for run, cell in zip(("r3", "r4", "r5", "gem"), parts, strict=False):
            got = nums(cell)
            want = exp[(key, run)]
            check(
                all(abs(g - w) < 0.06 for g, w in zip(got, want, strict=False)),
                f"Table 2 {key} {run}: {got} vs {want}",
            )

    # Table 3: architecture study (R2b) vs metrics_final.json.
    arch = json.loads((ROOT / "results/analysis/arch-study/metrics_final.json").read_text())[
        "methods"
    ]
    arows = re.findall(
        r"^\s*(Prior|TF-IDF|Qwen3-Emb-0\.6B \+ linear|Qwen3-Emb-0\.6B \+ MLP"
        r"|EmbeddingGemma-2 \+ linear|EmbeddingGemma-2 \+ MLP|E5-base-v2 \+ linear"
        r"|E5-base-v2 \+ LoRA)\s*&\s*([\d.]+)\s*&\s*([\d.]+)\s*&\s*([\d.]+)"
        r"\s*&\s*([\d.]+)\s*&\s*([\d.]+)\s*&\s*([\d.]+)",
        ARCH,
        re.MULTILINE,
    )
    check(len(arows) == 8, f"Table 3 parsed {len(arows)} rows")
    amap = {
        "Prior": "prior",
        "TF-IDF": "tfidf",
        "Qwen3-Emb-0.6B + linear": "qwen_linear",
        "Qwen3-Emb-0.6B + MLP": "qwen_mlp",
        "EmbeddingGemma-2 + linear": "embeddinggemma2_linear",
        "EmbeddingGemma-2 + MLP": "embeddinggemma2_mlp",
        "E5-base-v2 + linear": "e5_base_v2_linear",
        "E5-base-v2 + LoRA": "e5_base_v2_lora",
    }
    for name, *vals in arows:
        m = arch[amap[name]]
        want_arch = [
            m["macro_f1_3"],
            m["auroc"]["examples"],
            m["auroc"]["constraints"],
            m["auroc"]["error_behaviour"],
            m["brier"],
            m["ece"],
        ]
        check(
            all(abs(float(v) - w) < 6e-4 for v, w in zip(vals, want_arch, strict=False)),
            f"Table 3 {name}: {vals} vs {want_arch}",
        )

    # Table 4: recompute all eight rows from OOF predictions + SC outcomes.
    pred = json.loads((ROOT / "results/analysis/value-study/predictions.json").read_text())
    val = json.loads((ROOT / "results/analysis/value-study/value_results.json").read_text())
    sc_rows = load("r4-sc-37flash")
    h37 = load("r3-vertex-3p7flash")
    cond_of_cat = {
        "signature_types": "SC_SIG",
        "examples": "SC_EX",
        "constraints": "SC_CON",
        "error_behaviour": "SC_ERR",
    }
    sc = {cond_of_cat[c]: task_means(sc_rows, cond_of_cat[c]) for c in cond_of_cat}
    h0v = task_means(h37, "H0")
    tasks, cats = pred["tasks"], pred["categories"]
    y = np.asarray(pred["y"])
    n, nc = y.shape
    y_re = np.array([[sc[cond_of_cat[c]][t] - h0v[t] for c in cats] for t in tasks])
    check(float(np.max(np.abs(y - y_re))) < 1e-6, "value-study gains != SC - H0")
    k_fixed = json.loads((R / "r4-sc-37flash/manifest.json").read_text())["fixed_policy_k"]
    nontied = [i for i in range(n) if y[i].max() - y[i].min() > 1e-9]
    pair_n = sum(
        1 for i in range(n) for a in range(nc) for b in range(nc) if y[i, a] > y[i, b] + 1e-9
    )
    check(
        len(nontied) == 33 and pair_n == 119, f"value non-tied tasks/pairs {len(nontied)}/{pair_n}"
    )
    check("119 non-tied category pairs arising from 33" in VAL, "Table 4 caption pair count")
    check(abs(val["correlation_of_presence_with_gain"] - 0.0675) < 1e-4, "presence-gain rho")
    vrows = re.findall(
        r"^\s*(Presence|Utility|Presence \$\\times\$ utility \(fixed\)|Category prior"
        r"|Value regression|Logistic value model|Pairwise value ranker|Oracle)\s*&(.*?)\\\\",
        VAL,
        re.MULTILINE,
    )
    check(len(vrows) == 8, f"Table 4 parsed {len(vrows)} rows")
    vmap = {
        "Presence": "presence",
        "Utility": "utility",
        "Presence $\\times$ utility (fixed)": "presence_x_utility",
        "Category prior": "category_prior",
        "Value regression": "ridge_embed",
        "Logistic value model": "logistic_embed",
        "Pairwise value ranker": "ranker",
    }

    def _cells(cells: str) -> list[float | None]:
        out: list[float | None] = []
        for raw in [x.strip() for x in cells.split("&")]:
            c = raw.replace("$", "").strip()
            m = re.match(r"[\d.]+", c)
            out.append(None if c in ("---", "--") else (float(m.group()) if m else None))
        return out

    for name, cells in vrows:
        got_val = _cells(cells)
        check(len(got_val) == 3, f"Table 4 {name} cells {cells}")
        if name == "Oracle":
            want_val = [None, round(100 * val["oracle_top1_sc_pass"], 1), None]
        else:
            pr = np.asarray(pred["pred"][vmap[name]])
            pair_ok = sum(
                int(pr[i, a] > pr[i, b])
                for i in range(n)
                for a in range(nc)
                for b in range(nc)
                if y[i, a] > y[i, b] + 1e-9
            )
            top1 = pr.argmax(axis=1)
            chosen = [
                np.argsort(-pr[i], kind="stable")[: min(k_fixed[tasks[i]], nc)] for i in range(n)
            ]
            top1_sc = np.mean([sc[cond_of_cat[cats[top1[i]]]][tasks[i]] for i in range(n)])
            mean_sel = np.mean(
                [np.mean([sc[cond_of_cat[cats[c]]][tasks[i]] for c in chosen[i]]) for i in range(n)]
            )
            want_val = [
                round(pair_ok / pair_n, 3),
                round(100 * top1_sc, 1),
                round(100 * mean_sel, 1),
            ]
        for j, (g, w) in enumerate(zip(got_val, want_val, strict=False)):
            if w is None:
                check(g is None, f"Table 4 {name} col {j}: {g} vs {w}")
            else:
                check(
                    g is not None and abs(g - w) <= (0.001 if j == 0 else 0.06),
                    f"Table 4 {name} col {j}: {g} vs {w}",
                )
    # P1 / learned policy (value/policy study)
    p1 = json.loads((ROOT / "results/analysis/value-study/p1_result.json").read_text())
    check(abs(p1["p1_pass_at_1"] * 100 - 81.3) < 0.05, "P1 pass")
    for key, diff, lo, hi in [
        ("P1-H3", 1.3, -1.3, 4.3),
        ("P1-H2", -2.3, -6.7, 1.7),
        ("P1-H0", 5.0, -1.3, 11.3),
    ]:
        d = p1["paired_diffs"][key]
        check(
            abs(100 * d["diff"] - diff) < 0.06
            and abs(100 * d["ci_low"] - lo) < 0.06
            and abs(100 * d["ci_high"] - hi) < 0.06,
            f"P1 {key} {d}",
        )
    check("81.3" in TEX and "80.0" in TEX and "83.7" in TEX and "$+1.3$" in TEX, "P1 text")

    # v2 detector numbers
    det = json.loads((ROOT / "results/detector-smoothed-v2/metrics.json").read_text())["detection"][
        "encoder"
    ]
    check("0.819" in TEX and "0.699" in TEX, "v2 detector macro text")
    check(
        abs(det["macro_f1"] - 0.819162) < 1e-5
        and abs(det["macro_f1_varying_labels"] - 0.698604) < 1e-5,
        "v2 detector macro",
    )
    check(
        "0.981" in TEX and "0.790" in TEX and "0.0298" in TEX and "0.0094" in TEX,
        "v2 detector text",
    )
    check("0.994" in TEX and "0.876" in TEX and "0.730" in TEX, "source-only text")
    for token in ["0.468", "0.154", "0.62--0.66", "499/500"]:
        check(token in TEX, f"detector text {token}")

    # audit / held-out / v1 headline tokens
    tokens = [
        "16.7",
        "60.5",
        "41.3",
        "12.8",
        "56.5",
        "44.3",
        "17.7",
        "47 H3",
        "8 H2",
        "215",
        "14.0",
        "8.4",
        "6.0",
        "12 of 12",
        "281 of 2{,}700",
        "129",
        "152",
        "146",
        "165",
        "87 went on",
        "27.7",
        "10.0",
        "9.7",
        "9.3",
        "28.7",
        "62.3",
        "52.0",
        "+12.0",
        "+6.0",
        "0.032",
        "4.78",
        "4{,}500",
        "1{,}500",
        "2.09",
        "2{,}700",
        "59.3M",
        "21.6M",
        "16 of 54",
        "40 of 154",
        "6 of 40",
        "20 of 106",
        "2.5",
        "3.9",
        "42.9",
        "85.7",
        "67.3",
        "48.1",
        "58.8",
        "62.7",
        "42.0",
        "42.7",
        "48.9",
        "57.1",
        "42.8",
        "31.9",
        "51.4",
        "5.6",
        "0.044",
        "38 of 4{,}500",
    ]
    for tok in tokens:
        check(tok in TEX, f"missing text token: {tok}")
    # audit primary values from clarification.json
    clar = json.loads((ROOT / "results/analysis-r3/clarification.json").read_text())
    h3 = clar["answer_fidelity"]["H3"]["overall"]
    h2 = clar["answer_fidelity"]["H2"]["overall"]
    check(
        abs(h3["refusal_rate"] * 100 - 16.7) < 0.1
        and abs(h3["informative_rate_of_substantive"] * 100 - 41.3) < 0.1,
        "audit H3",
    )
    check(
        abs(h2["refusal_rate"] * 100 - 60.5) < 0.1
        and abs(h2["informative_rate_of_substantive"] * 100 - 17.7) < 0.1,
        "audit H2",
    )
    up = clar["uptake"]["literal_uptake"]
    check(
        up["all"]["literals"] == 215
        and up["all"]["in_h3_solution"] == 30
        and up["all"]["in_discard_solution"] == 18
        and up["all"]["in_h0_solution"] == 13,
        "audit uptake",
    )

    # Figure 2: task-level win/tie/loss on r4 held-out, capped units zeroed (same primary rule
    # as Table 1).
    def tm_r4(cond: str) -> dict[str, float]:
        m: dict[str, list[bool]] = {}
        for r in r4:
            if r["condition"] != cond:
                continue
            v = bool(r.get("pass")) and not any(
                r.get(f) for f in ("context_cap_hit", "turn_cap_hit")
            )
            m.setdefault(r["task_key"], []).append(v)
        return {k: float(np.mean(v)) for k, v in m.items()}

    hrows = re.findall(r"\\hrow\{.*?\}\{(\d+)\}\{(\d+)\}\{(\d+)\}", TEX)
    check(len(hrows) == 3, f"Figure 2 parsed {len(hrows)} rows")
    for got, (a, b) in zip(hrows, [("B1", "H0"), ("H3", "H2"), ("H3", "DISCARD")], strict=False):
        ma, mb = tm_r4(a), tm_r4(b)
        ks = sorted(set(ma) & set(mb))
        w = sum(ma[k] > mb[k] + 1e-9 for k in ks)
        n_loss = sum(ma[k] < mb[k] - 1e-9 for k in ks)
        t = len(ks) - w - n_loss
        check(
            tuple(map(int, got)) == (w, t, n_loss),
            f"Figure 2 {a} vs {b}: {got} vs {(w, t, n_loss)}",
        )

    # BigCodeBench gap (pilot + held-out) and the 7-task literal probe.
    bcb = json.loads((ROOT / "results/analysis-bigcodebench/bigcodebench_gap.json").read_text())
    bp = bcb["runs"]["r3-pilot"]
    bh = bcb["runs"]["r4-heldout"]
    check(
        abs(100 * bp["gap"]["pass_at_1"]["B1"] - 67.3) < 0.06
        and abs(100 * bp["gap"]["pass_at_1"]["H0"] - 48.1) < 0.06,
        "BCB pilot",
    )
    check(abs(100 * bp["gap"]["B1_minus_H0"]["mean"] - 19.1) < 0.06, "BCB pilot gap")
    check(
        abs(100 * bh["gap"]["pass_at_1"]["B1"] - 56.3) < 0.06
        and abs(100 * bh["gap"]["pass_at_1"]["H0"] - 47.2) < 0.06
        and abs(100 * bh["gap"]["B1_minus_H0"]["mean"] - 9.1) < 0.06,
        "BCB heldout",
    )
    check(
        bp["funnel"]["b1_advantage"]["units_with_decisive_literal"] == 6
        and bp["funnel"]["b1_advantage"]["units"] == 40,
        "BCB pilot literals",
    )
    check(
        bh["funnel"]["b1_advantage"]["units_with_decisive_literal"] == 20
        and bh["funnel"]["b1_advantage"]["units"] == 106,
        "BCB heldout literals",
    )
    check(
        abs(100 * bp["gap"]["contribution_tasks_with_decisive_literal"] - 2.5) < 0.06
        and abs(100 * bh["gap"]["contribution_tasks_with_decisive_literal"] - 3.9) < 0.06,
        "BCB contributions",
    )
    h3g = bh["h3"]
    check(
        h3g["tasks"] == 7
        and abs(100 * h3g["pass_at_1_on_these_tasks"]["B1"] - 85.7) < 0.06
        and abs(100 * h3g["pass_at_1_on_these_tasks"]["H3"] - 42.9) < 0.06
        and h3g["pass_at_1_on_these_tasks"]["H0"] == 0.0,
        "BCB H3 probe",
    )
    # Audit: source confound, not-asked tasks, error false alarms, informative-by-category,
    # unsupported literals.
    bs = clar["gap"]["by_source"]
    check(
        abs(100 * bs["bigcodebench"]["B1"] - 67.3) < 0.06
        and abs(100 * bs["humanevalplus"]["B1"] - 83.3) < 0.06
        and abs(100 * bs["mbppplus"]["B1"] - 58.8) < 0.06
        and abs(100 * bs["mbppplus"]["H0"] - 62.7) < 0.06,
        "source gap",
    )
    na = clar["gap"]["by_category"]["examples"]["not_asked"]
    check(
        na["tasks"] == 33
        and na["sources"]["bigcodebench"] == 32
        and abs(100 * na["B1_minus_H0"]["mean"] - 21.2) < 0.06
        and abs(100 * na["H3_minus_H0"]["mean"] + 1.0) < 0.06,
        "not-asked audit",
    )
    qp = clar["question_profile"]["H3"]["categories"]
    bc = clar["answer_fidelity"]["H3"]["by_category"]
    check(
        qp["error_behaviour"] == 87
        and bc["error_behaviour"]["field_present_answers"] == 21
        and bc["error_behaviour"]["field_absent_answers"] == 66,
        "error question false alarms",
    )
    for c, want_rate in [
        ("constraints", 12.8),
        ("examples", 56.5),
        ("signature_types", 44.3),
        ("error_behaviour", 60.0),
    ]:
        check(
            abs(100 * bc[c]["informative_rate_of_substantive"] - want_rate) < 0.1,
            f"informative {c}",
        )
    check(
        h3["with_unsupported_literal"] == 47
        and h3["tasks_with_unsupported_literal"] == 14
        and h2["with_unsupported_literal"] == 8,
        "unsupported literals",
    )
    cm = (ROOT / "results/analysis-r3/clarification.md").read_text()
    for field, nonov, novel in [
        ("signature_types", 45, 9),
        ("examples", 7, 59),
        ("constraints", 40, 4),
        ("error_behaviour", 1, 6),
    ]:
        m = re.search(rf"^\| {field} \| \d+ \| [\d.]+ \| (\d+) \| (\d+) \|", cm, re.MULTILINE)
        check(
            m is not None and int(m.group(1)) == nonov and int(m.group(2)) == novel,
            f"field novelty {field}",
        )
    for tok in [
        "66 of 87",
        "45 of 100",
        "40 of 54",
        "59 of 100",
        "6 of its 10",
        "33 tasks",
        "+21.2",
    ]:
        check(tok in TEX, f"audit token {tok}")
    # H5 ridge-critic feasibility probe.
    cr = json.loads(
        (ROOT / "results/analysis/critic-h5/critic_r3-vertex-3p8flash.json").read_text()
    )["models"]["full"]
    check(
        abs(cr["condition_mean_spearman"] - 0.9874) < 1e-3
        and abs(cr["critic_selected_realized_pass"] - 0.78) < 1e-3
        and abs(cr["always_H3"] - 0.8067) < 1e-3,
        "critic probe",
    )
    check("Spearman 0.99" in TEX and "78.0" in TEX and "80.7" in TEX, "critic text")

    # PDF boundary
    try:
        from pypdf import PdfReader

        pdf = PdfReader(str(ROOT / "paper/main.pdf"))
        p8 = " ".join((pdf.pages[7].extract_text() or "").split())
        p9 = " ".join((pdf.pages[8].extract_text() or "").split())
        check(len(pdf.pages) >= 9, "PDF too short")
        check(
            "Team contributions" not in p8 and p9.startswith("Team contributions"),
            "body/back-matter boundary",
        )
        check("critic-h5" in p8, "body does not end with artifacts")
        pages = len(pdf.pages)
    except ImportError:
        pages = None
    print(
        json.dumps(
            {
                "tables": {
                    "conditions": len(rows),
                    "contrasts": len(crows),
                    "arch": len(arows),
                    "value": len(vrows),
                },
                "pdf_pages": pages,
                "body_pages": 8,
                "status": "ok",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
