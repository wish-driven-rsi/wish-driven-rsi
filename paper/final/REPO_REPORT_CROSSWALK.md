# Report ↔ repository verification (post-milestone branch, PR #86)

**Merged:** PR [#86](https://github.com/wish-driven-rsi/wish-driven-rsi/pull/86) into `main` as merge commit
`2ae29ed9` on 2026-12-18 (branch `feat/clarification-value`, commit `57bc3942`; 7 files, +1,906).
The branch was based on the `main` tip (`2d594ee2`) and changed no existing files. **PR CI and
post-merge `main` CI are green** (Repo hygiene, Lint, Type-check, Test Python 3.12; run
[50208515925](https://github.com/wish-driven-rsi/wish-driven-rsi/actions/runs/50208515925)).

**Report:** `COMS4705_Final_Report_Gemini_full.pdf` (8-page body).
**Repo:** https://github.com/wish-driven-rsi/wish-driven-rsi/tree/main/notebooks

## Result numbers: where they are found now

| Report element | Report numbers | Found in merged repo | Verified |
| --- | --- | --- | --- |
| Table 1 (r3/r4/r5/r2b) | pilot/held-out/14B pass@1 | `results/runs/{r3-pilot,r4-heldout,r5-qwen14b,r2b-pilot}/results.jsonl` (main; byte-identical to report bundle) | yes |
| Table 1 (Gemini 3.8) | 72.7 / 75.7 / 75.7 / 76.3 / 80.7 / 74.0 / 73.0 / 50.0 / 74.0; B2 any-of-five 80.7 | `notebooks/pilot_outcomes.json` `flash38`; recomputed in `final_gemini_critic.ipynb` §1 | yes, all 3,000 outcome values match archived run |
| Table 2 (r3/r4/r5) | contrasts + CIs; Holm p=.032 | `results.jsonl`, `r4-heldout/confirmatory.json` (main) | yes |
| Table 2 (Gemini) | −3.0, +5.0, +0.7, +6.7, +4.3 with CIs | `notebooks/pilot_outcomes.json` `flash38`; three printed in `final_gemini_critic.ipynb` §1 | yes, all five recomputed |
| Table 3 | all 8 rows (0.577 … 0.678, AUROCs, Brier, ECE) | `notebooks/detector_oof.json["metrics"]`; printed in `final_detector.ipynb` §1 | yes, exact match for all 8; 6 OOF matrices match archive exactly |
| Table 4 + caption | all 8 rows; 33 tasks / 119 pairs; 77/119 vs 65/119; ρ=.07 | `notebooks/pilot_outcomes.json` + `pilot_qwen.npy`; `final_value_policy.ipynb` §2–3 | yes, all rows recomputed; selections 100/100 |
| P1 / P_learned | 81.3 vs 80.0 vs 83.7; +1.3 [−1.3,+4.3]; 57 changed questions | `notebooks/pilot_outcomes.json` `flash37.P1`; `final_value_policy.ipynb` §4 | yes, outcomes match archived run; budget equal |
| H5 critic | 78.0% vs 80.7%; Spearman 0.99 | `notebooks/pilot_outcomes.json` + `pilot_qwen.npy`; `final_gemini_critic.ipynb` §2 | yes, .987 / 78.0% / 80.7% |
| Audit §4.5 | refusal/informative rates, 66/87, 47/8 unsupported, uptake 30/18/13, 33 not-asked, BCB gaps | `results/analysis-r3/clarification.json/.md`, `results/analysis-bigcodebench/` (main) | yes (bundle `scripts/check_report.py` recomputes; repo artifacts identical) |
| Figure 1 | `mbppplus/749`, scores 0.50/0.47/0.20, H0 0/3, H3 3/3 | `results/runs/r3-pilot/units/H3/0/mbppplus__749.json` + H0 units + `results/levels/tasks.jsonl` (main) | yes |
| Figure 2 | 62/197/41, 56/181/63, 56/198/46 | `results/runs/r4-heldout/results.jsonl` (main), capped units zeroed | yes |
| Architecture facts | E5 LoRA 0.678 vs 0.649; Qwen MLP .638 vs .654; Gemma .659/.658; 7/85 error flags + 13 FP vs 2/85; 1,339,392 adapters + 2,307 head | `notebooks/README.md`, `notebooks/detector_oof.json`; params counted from `intfloat/e5-base-v2` config + PEFT `all-linear` (r=8) | yes; E5 LoRA examples AUROC .222 with all 500 probs > .71 and 9 R2b negatives reproduced |
| Detector/audit setup | 500 R2b tasks; labels 491/293/85; R2b nine negatives, v2 one | `notebooks/detector_oof.json` + `results/runs/r2b-pilot/smoothing/wishes.jsonl` + `results/levels/tasks.jsonl` (main) + `results/detector-smoothed-v2` | yes: 500 = smoothing minus 100 pilot, order matches, labels match field presence |
| Value/policy facts | SC 75.0/79.3/78.7/75.7; gains −1.3/+3.0/+2.3/−0.7; ρ=.0675; 1,500 units | `notebooks/pilot_outcomes.json` `flash37`; `final_value_policy.ipynb` §1,4 | yes; 100% outcome match to archived SC/P1 runs |
| Gemini setup | 2,700 units; R2b levels/wishes/detector; 9 conditions | `notebooks/pilot_outcomes.json` `flash38` (2,700 samples); `final_gemini_critic.ipynb` | yes |
| README numbers | 53.7/44.3; 55.0/54.0; 56.3/57.2; 0.678/0.649; 77/119 vs 65; 78.0/80.7; 1.34M | `notebooks/README.md`, checked against run records | yes |

## A100 robustness revision (2026-12-17)

| Report element | Report numbers | Archived files | Verified |
| --- | --- | --- | --- |
| §4.6 matched E5 rerun | head-only 0.668 vs LoRA 0.669; diff +0.001 [−0.039, +0.044]; error F1 0.125 vs 0.118; 25 fits/arm | `results/analysis/e5-matched/{matched_oof.npz,matched_metrics.json,settings.json,fold_*.json}` | yes: recomputed metrics/TP-FP/params/fits from OOF and fold JSONs; A100-SXM4-80GB in settings |
| §4.6 v2 detector LoRA | 0.787 (0.644 varying) vs frozen linear 0.819 (0.699); diff −0.054 [−0.093, −0.019]; error F1 0 → 0.154; 30 nested fits | `results/analysis/v2-lora-value/{v2_lora_value_results.json,v2_lora_value_predictions.npz}` | yes: recomputed from saved OOF arrays |
| §4.7 neural value model | pairwise 0.613 (73/119), top-1 80.7%, mean selected 78.6% vs logistic 0.647 (77/119), 80.7%, 78.3% | `results/analysis/v2-lora-value/*` | yes: recomputed from saved value OOF arrays |

The matched E5 rerun (`colab/06_e5_lora_audit.ipynb`, full mode) and v2 run
(`colab/07_v2_lora_neural_value_a100.ipynb`, full mode) were returned on 2026-12-17; the exact
uploaded archives are retained under `results/analysis/a100-results/` (with SHA-256 sums); the
original E5 LoRA fits ran locally. The archived v2 bootstrap CI is [−0.0931, −0.0195]; an
axis-corrected recomputation gives [−0.0935, −0.0194] (see `PROVENANCE.md` §7).

## Verification performed

- **Branch data vs archived runs:** `flash38` 1,000 task–condition vectors (3,000 outcomes) matched 100%; `flash37`/SC/P1 900
  task–condition vectors (2,700 outcomes) matched 100%; B2 first-sample and any-of-five match; learned P1 selections 100/100; fixed
  selections 100/100 (`fixed_policy_asked`); `pilot_qwen.npy` 100×1,024 float32 unit-norm.
- **Detector data vs archive:** all 8 metrics exact; 5 OOF matrices + E5 LoRA matrix exact
  (E5 LoRA recovered from `oof_probs_e5_base_v2_lora.npz`, as README states); labels/wishes/
  order exact; E5 LoRA error TP/FP 7/13 vs frozen 2/0.
- **Notebooks:** all three executed end-to-end on CPU in a clean Python 3.12 env (audit/
  analysis paths; no API keys); outputs match the report. Full E5 LoRA GPU retraining was not
  rerun (README discloses this; 25 adapter fits).
- **Tests:** 248 relevant repository tests passed, and the full local suite passed
  (**759 tests, 0 failures/errors/skips**). PR CI passed: Lint (ruff), Type-check (mypy),
  Repo hygiene (pre-commit), Test (Python 3.12).
- **Hygiene:** SHA-256 constants in the notebooks match `detector_oof.json`,
  `pilot_outcomes.json`, `pilot_qwen.npy`; codespell/JSON/newline checks clean.

## Caveats / not in the repo

- **Gemini token totals** (59.3M input, 21.6M output+reasoning) and the "course GCP credits"
  note in report §4.4 are not in the repo's compact data; they come from the archived
  `r3-vertex-3p8flash` unit traces (`totals`), which are in the report bundle only.
- SC/P1 USD estimates ($3.84/$5.75) are in the archived API manifests, not the repo (and are
  not claimed in the report).
- **EmbeddingGemma OOF matrices** are not included; only metric summaries (README says so).
  The E5 LoRA matrix is recovered, not retrained.
- `r3-vertex-3p7flash` is partial (B3 70/300) and B3 is excluded (README says so).
- Value/policy and critic use the **R2b detector** (README says so); Figure 1's scores use the
  **v2** detector units in the main repo. Report §4.7 relies on the 3.7/R2b setup but does not
  spell out "R2b detector" there; optional wording clarification for a future revision.
