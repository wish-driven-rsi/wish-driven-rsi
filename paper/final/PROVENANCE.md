# Where the numbers in the report come from

**Short answer.** Every quantitative claim in `paper/main.pdf` is derived from archived
experimental records in this bundle (`results/runs/*/results.jsonl`, `results/analysis*/`,
`results/levels-v2/`, `results/detector-smoothed-v2/`) or — for a few v1 unit-level counts — from
unit traces in the public milestone repo (`wish-driven-rsi`, path `results/runs/*/units/`).
Nothing was typed in by hand. `scripts/check_report.py` recomputes Tables 1–4, Figure 2, the
B2 any-of-five rate, P1 and the audit/BigCodeBench/critic values from those files.

Verify from the bundle root:

```bash
python scripts/check_report.py
# {"tables": {"conditions": 9, "contrasts": 5, "arch": 8, "value": 8},
#  "pdf_pages": 11, "body_pages": 8, "status": "ok"}
```

Notebook `colab/01_verify_reported_digits.ipynb` runs this check on Colab;
`colab/03_value_policy_reproduce.ipynb` independently recomputes Table 4 and P1 from raw
`results.jsonl` rows; `colab/00_milestone_repo_verify.ipynb` re-derives the milestone-repo
numbers (r2b, r3, r4, r5, v2 detector).

---

## 1. Runs and raw records

One row in `results/runs/<run>/results.jsonl` is one generation unit (task × condition ×
sample). `results/runs/<run>/units/` holds per-unit traces when included.

| Run ID | Report use | Model | Protocol / inputs | Units | Raw records (bundle) |
| --- | --- | --- | --- | ---: | --- |
| `r2b-pilot` | v1 artifact (§4.3) | `Qwen/Qwen3-8B-AWQ` | v1 parser/smoothing; 100 pilot tasks, 9 conditions × 3 samples | 2,700 | `results/runs/r2b-pilot/{results.jsonl,summary.json,bootstrap.json}` |
| `r3-pilot` | v2 pilot (Tables 1–2, §4.1), audit (§4.5), BigCodeBench gap | `Qwen/Qwen3-8B-AWQ` | v2 levels; 2,700 | `results/runs/r3-pilot/{results.jsonl,summary.json,bootstrap.json,smoothing/}` |
| `r4-heldout` | preregistered held-out (Tables 1–2, §4.2, Fig. 2) | `Qwen/Qwen3-8B-AWQ` | v2 levels; 300 tasks, 5 conditions × 3 samples | 4,500 | `results/runs/r4-heldout/{results.jsonl,confirmatory.json,confirmatory_final_workspace.json,summary.json}` |
| `r5-qwen14b` | model swap (Tables 1–2, §4.1) | `Qwen/Qwen3-14B-AWQ` | v2 levels; 100 tasks, 5 conditions × 3 samples | 1,500 | `results/runs/r5-qwen14b/{results.jsonl,summary.json}` + `results/analysis-r5/model_swap.json` |
| `r3-vertex-3p8flash` | Gemini 3.8 replication (Tables 1–2, §4.4), critic probe | `google/gemini-3.8-flash` | **R2b** levels/wishes/detector; 100 tasks, 9 conditions × 3 samples | 2,700 | `results/runs/r3-vertex-3p8flash/{results.jsonl,units/,report.md,manifest.json}` |
| `r3-vertex-3p7flash` | fixed baselines for §4.7/Table 4 (H0, H2, H3, B1) | `google/gemini-3.7-flash` | R2b levels; 8 conditions; **B3 partial (70/300) and unused**; H0/H2/H3/B1 = 1,200 units used | 2,170 run | `results/runs/r3-vertex-3p7flash/{results.jsonl,manifest.json}` |
| `r4-sc-37flash` | single-category outcomes (§4.7) | `google/gemini-3.7-flash` | R2b detector + smoothing; SC_SIG/SC_EX/SC_CON/SC_ERR × 100 tasks × 3 | 1,200 | `results/runs/r4-sc-37flash/{results.jsonl,units/,manifest.json}` |
| `r4-p1-37flash` | learned policy \(P_{\text{learned}}\) (§4.7) | `google/gemini-3.7-flash` | R2b detector + smoothing; P1 × 100 tasks × 3; selections in `results/analysis/value-study/selections_P1.json` | 300 | `results/runs/r4-p1-37flash/{results.jsonl,units/,manifest.json}` |

Derived artifacts, not runs:

| Artifact | Report use | Source (bundle) | Produced by |
| --- | --- | --- | --- |
| Level corpus / splits | §3.1 | `results/levels-v2/{stats.json,manifest.json}`, `results/levels-v2/tasks.jsonl` | repo `src/wishrec/{parse,levels,split,build,materialize,validate}.py` |
| v2 detector | §3.3, §4.6 | `results/detector-smoothed-v2/{metrics.json,manifest.json,model.json}` | repo `src/wishrec/detector/*` on 500 smoothed v2 train wishes |
| Source-only baseline | §4.6 | `results/analysis-r3/source_baseline.json` | repo `src/wishrec/analysis/source_baseline.py` |
| Clarification audit | §3.3, §4.5 | `results/analysis-r3/{clarification.json,clarification.md}` | repo `src/wishrec/analysis/clarification.py` |
| BigCodeBench gap | §4.1, §4.5 | `results/analysis-bigcodebench/{bigcodebench_gap.json,.md}` | repo `src/wishrec/analysis/bigcodebench_gap.py` |
| Model swap | §4.1 | `results/analysis-r5/model_swap.json` | repo `src/wishrec/analysis/model_swap.py` |
| Held-out power / sensitivity | §4.2, §5 | `results/analysis-r3/heldout_power.json`, `results/runs/r4-heldout/confirmatory_final_workspace.json` | repo analysis scripts |
| Detector architecture study | Table 3, §4.6 | `results/analysis/arch-study/{metrics_final.json,metrics_e5_base_v2_lora.json,oof_probs_final.npz,oof_probs_e5_base_v2_lora.npz}` | `scripts/arch_study_frozen.py`, `arch_study_lora.py`, `arch_finalize.py`; recovered matrix audited in `colab/06_e5_lora_audit.ipynb` |
| Matched E5 LoRA rerun (A100) | §4.6, §6 | `results/analysis/e5-matched/{matched_oof.npz,matched_metrics.json,settings.json,audit.json,fold_*.json,fold_*.npz}` | `colab/06_e5_lora_audit.ipynb` full mode (25 fits/arm, A100 80GB) |
| v2 detector LoRA + neural value (A100) | §4.6, §4.7, Table 4 | `results/analysis/v2-lora-value/{v2_lora_value_results.json,v2_lora_value_predictions.npz}` | `colab/07_v2_lora_neural_value_a100.ipynb` full mode |
| Value predictors | Table 4, §4.7 | `results/analysis/value-study/{predictions.json,value_results.json,selections_P1*.json}` | `scripts/value_analysis.py` |
| Learned-policy evaluation | §4.7 | `results/analysis/value-study/p1_result.json` | `scripts/p1_analysis.py` |
| H5 critic probe | §6 | `results/analysis/critic-h5/critic_r3-vertex-3p8flash.json` | `scripts/critic_h5.py` |

Data provenance for the Qwen runs is recorded in `results/runs/{r3-pilot,r4-heldout,r5-qwen14b}/data_provenance.json`
(commits, level manifest hashes, A100 type, visible-test policy). `r3-vertex-3p8flash`,
`r4-sc-37flash` and `r4-p1-37flash` were produced for this report by `scripts/run_vertex_full.py`
and `scripts/run_value_study.py` (the latter reuses `run_vertex_full.py` for the Vertex client).

---

## 2. Report element → source

| Report element | What is reported | Where it comes from | Verification |
| --- | --- | --- | --- |
| Abstract / §1 headline | 54.3→66.3 (+12.0); 63.6 vs 57.6 (+6.0, Holm p=.032); Gemini −3.0; ρ=.07; E5+LoRA .678 vs .654 (matched .668 vs .669); v2 LoRA .787 vs .819; logistic .647 vs neural .613; 81.3 vs 80.0 | Tables 1–4 and analyses below | Recomputed (check_report) |
| Table 1 | pass@1 by condition and run | `r3-pilot`, `r4-heldout`, `r5-qwen14b`, `r3-vertex-3p8flash` `results.jsonl`; per-task mean over 3 samples, then task mean; B2 row uses first direct sample (`pass_at_1`); caption any-of-five uses `pass` (r3 55.7, Gemini 80.7); r4 zeroes capped units | Recomputed (check_report) |
| Table 2 | paired differences with 95% task-bootstrap CIs | 2,000 resamples of tasks, seed 20261121, percentile CI, from `results.jsonl`; r4 Holm decisions/p from `r4-heldout/confirmatory.json` | Recomputed contrasts; Holm tokens checked |
| Table 3 | 3-label OOF macro-F1/AUROC/Brier/ECE | `results/analysis/arch-study/metrics_final.json` (+ `metrics_e5_base_v2_lora.json` for the E5 LoRA config) | Recomputed all 8 rows |
| Table 4 | pairwise accuracy, top-1 SC pass, mean selected SC pass | `predictions.json` OOF probabilities + `r4-sc-37flash/results.jsonl` + `r3-vertex-3p7flash` H0 + `r4-sc-37flash/manifest.json` `fixed_policy_k`; neural row from `v2-lora-value/v2_lora_value_predictions.npz` | Recomputed all 9 rows; caption 33 tasks/119 pairs verified |
| Figure 1 | `mbppplus/749`: detector scores 0.50/0.47/0.20; H0 0/3, H3 3/3 | `r3-pilot/units/H3/0/mbppplus__749.json` (`detector_questions`, `questions`, `stakeholder_answers`) + H0 units; wish/stub/test from `results/levels-v2/tasks.jsonl` | Units in public repo; scores/outcomes match |
| Figure 2 | win/tie/loss: 62/197/41, 56/181/63, 56/198/46 | `r4-heldout/results.jsonl`, task pass@1 with capped units zeroed (same rule as Table 1) | Recomputed (check_report) |
| §3.1 data | 1,682 rows → 1,100 tasks; sources/splits; 265/499/71 labels | `results/levels-v2/stats.json` (`counts`, `splits`), `results/levels-v2/manifest.json`, `results/detector-smoothed-v2/metrics.json` (`data.label_counts`) | Numeric values in JSON; tokens checked |
| §3.2 harness | turn/question budgets, 12 turns, 5-question budget, 16,384 tokens; run IDs and costs | Run manifests (`config`), `r3/r4/r5` `data_provenance.json`, `report.md`; GPU-hours from repo `COLAB_RUN.md` (r3 3.654, r5 2.094) and repo paper for r4 (4.78) | Protocol facts from manifests |
| §3.3 detector/policy | 5-label macro-F1 .819 (.699 varying); calibrated presence × utility, threshold .1993; question profile; 66 of 87 error questions false alarms | `results/detector-smoothed-v2/metrics.json`; `results/analysis-r3/clarification.json` (`question_profile`, `answer_fidelity.H3.by_category.error_behaviour`: 87 answers, 21 present, 66 absent) | Metrics and error counts verified |
| §3.4 protocol | 300 tasks, 5 conditions, 4,500 units; deviations; sensitivity (+5.6, p=.044) | `r4-heldout/confirmatory.json`, `confirmatory_final_workspace.json`; `r4-heldout/manifest.json` | Decisions and values match JSON |
| §4.1 r3 pilot | 12.0 gap; contrasts; recovery; 966 AssertionError; 18 no-solution; per-source gaps; literal funnel; Qwen3-14B; costs | `r3-pilot/results.jsonl`; `analysis-r3/clarification.json` (`gap.by_source`); `analysis-bigcodebench/bigcodebench_gap.json`; `analysis-r5/model_swap.json`; `summary.json` | Tables/contrasts recomputed; source/BCB/literal numbers checked |
| §4.2 r4 held-out | P1 +6.0 [1.7,10.6] Holm .032; P2/P3/P4; category sensitivity; 38 no-solution; 4.78 GPU-h; 43.8M tokens | `r4-heldout/confirmatory.json`; `confirmatory_final_workspace.json`; `analysis-r3/heldout_power.json`; `summary.json` | Table 1–2 recomputed; sensitivity/counts from JSON |
| §4.3 v1 artifact | B1 62.3/H0 52.0; H1 28.7, H2 44.3, H3⁻ 42.7; H3−H2 +9.3; 281 no-solution (129 harness-ended/152 explicit); 146/54/55; guard 165 (73/59/33), 87 passed; gains 27.7/10.0/9.7 | Pass@1 from `r2b-pilot/results.jsonl` vs `r3-pilot`; 281 and condition split from `r2b-pilot/results.jsonl` `bucket=NoSolution`; 129/152 from public repo `results/analysis/nosolution_causes.json`; guard counts from public repo `r3-pilot/units/**` field `finish_refused` | Pass@1/NoSolution/gains from bundle; split/guard from repo units (see §4) |
| §4.4 Gemini | B1 72.7/H0 75.7 (−3.0); H3 80.7; H3−H3 +6.7; 59.3M input, 21.6M output+reasoning | `r3-vertex-3p8flash/results.jsonl`; token sums from `units/**/totals` (`input_tokens` 59,309,888; `total_tokens − input_tokens` = 21.57M; billed output+reasoning) | Tables 1–2 recomputed; tokens recomputed from units |
| §4.5 audit | refusals 16.7/60.5; informative 41.3/17.7 and by category; 47/8 unsupported; uptake 30/18/13 of 215; informative split −0.5/+9.5 on 72/28 tasks; task-level 45/40/59/6; 33 not-asked (32 BCB) +21.2; H3−H0 −1.0; BCB gap +19.1/+25.0/−3.9; 7-task probe | `analysis-r3/clarification.json` (`answer_fidelity.*`, `uptake`, `uptake.pass_conditional.{informative,not_informative}`, `gap.by_source`, `gap.by_category.examples.not_asked`); `clarification.md` field table; `analysis-bigcodebench/bigcodebench_gap.json` (`gap`, `funnel`, `h3`) | Most values recomputed in check_report; field table parsed from `clarification.md` |
| §4.6 detector/architecture | v2 metrics; source-only; within-source AUROC; R2b alignment; 8 architecture rows; R2b label counts; matched E5 rerun; v2 LoRA | `detector-smoothed-v2/metrics.json`; `analysis-r3/source_baseline.json`; `analysis/arch-study/metrics_final.json`; `analysis/e5-matched/*`; `analysis/v2-lora-value/*`; R2b labels | Detector tokens checked; architecture, matched E5 and v2 LoRA recomputed |
| §4.7 value/policy | SC pass and gains; ρ=.07; Table 4 incl. neural row; P1 81.3 vs 80.0; H2 83.7; 57/100 selections; example on `BigCodeBench/1003` | `r4-sc-37flash/results.jsonl` + `r3-vertex-3p7flash` H0; `predictions.json`; `p1_result.json`; `r4-p1-37flash/results.jsonl`; selections in `selections_P1.json`; neural row from `v2-lora-value` | Table 4 and P1 recomputed; notebook 03 recomputes from raw; neural row checked |
| §5 limitations | R2b architecture split, value/policy on 3.7, Gemini on R2b, held-out power, v1 comparison | Facts already mapped above | Same sources |
| §6 conclusion / H5 | restated headline numbers; critic Spearman .99, 78.0 vs 80.7 | same as above; `critic-h5/critic_r3-vertex-3p8flash.json` (`models.full`: .9874, .78, always_H3 .8067) | Critic values checked |
| Costs / tokens | 3.65, 4.78, 2.09 GPU-h; 23.6M/43.8M/12.0M local tokens; $0 paid API; 59.3M/21.6M Gemini tokens | `summary.json` `cost`/`time`; repo `COLAB_RUN.md`; `r3-vertex-3p8flash/units/**/totals`; manifests `spent_usd_estimate` (SC $3.84, P1 $5.75) | Local tokens from summaries; Gemini tokens from units; GPU-hours from repo run logs |

---

## 3. How the derived numbers are defined

- **pass@1**: for a condition, fraction of the 3 samples per task that pass; average over tasks.
  B2 has five direct samples; the table reports the first sample (`pass_at_1`) and the caption
  reports any-of-five (`pass`). r4 primary scoring zeroes units that hit the turn or context cap
  (`confirmatory.json` `cap_rule`).
- **Paired bootstrap**: resample tasks with replacement 2,000 times (seed 20261121); 95%
  percentile CI of the mean task-level difference. Holm correction for P1–P4 is in
  `r4-heldout/confirmatory.json` (Holm level .0125 for P1; p=.032).
- **Recovery**: (condition − H0)/(B1 − H0), descriptive.
- **SC outcomes**: SC$_c$ asks only category $c$ up front, compiles the answer, and runs H3's
  self-check/repair; observed gain per task-category is SC pass@1 − H0 pass@1.
- **Presence/value**: presence is the detector's calibrated probability on the R2b smoothed wish;
  ρ=.07 is Spearman across the 400 task-category cells (`value_results.json`).
- **Table 4 metrics**: pairwise accuracy compares predicted scores on ordered within-task pairs
  with distinct observed gains (119 pairs from 33 tasks; 64 tasks have all-tied gains);
  top-1 SC pass is the SC pass of the top-ranked category; mean selected SC pass averages the
  SC pass of the top-$k_t$ selected categories, $k_t$ from `r4-sc-37flash/manifest.json`.
- **P_learned**: top-$k_t$ categories by the logistic value model trained on four folds; fold
  excluded from calibration; paired differences vs fixed conditions from `p1_result.json`.
- **Detector**: 5-label macro-F1, AUROC, Brier, ECE from `detector-smoothed-v2/metrics.json`
  (out-of-fold on the 500 smoothed v2 train tasks); architecture study is 3-label out-of-fold
  on the 500 R2b train tasks (`arch-study/metrics_final.json`).
- **H5 probe**: ridge critic on condition descriptors + Qwen wish embeddings; variant-level
  Spearman, per-task realized pass (`critic-h5`; `models.full`), always-H3 baseline.
- **BigCodeBench funnel**: decisive literal counts, 7-task H3 probe, and gap contributions from
  `bigcodebench_gap.json` (`funnel`, `h3`, `gap`).

---

## 4. What is in the bundle vs. the public repo

- **In the bundle**: raw `results.jsonl` for all eight runs; analysis JSON/MD; unit traces for
  `r3-vertex-3p8flash`, `r4-sc-37flash`, `r4-p1-37flash`; level stats; detector; architecture,
  value and critic artifacts.
- **Only in the public repo** (`wish-driven-rsi`): local Qwen unit traces
  (`results/runs/{r2b-pilot,r3-pilot,r4-heldout,r5-qwen14b}/units/`), used for Figure 1,
  B2 any-of-five and the v1 guard counts; repo `results/analysis/nosolution_causes.json`
  for the v1 129-harness/152-explicit split; `COLAB_RUN.md` GPU-hour logs.
- **r2b manifest**: `r2b-pilot` predates the manifest schema; the bundle keeps its
  `results.jsonl`, `summary.json`, `bootstrap.json` and `detector-smoothed/`.
- **Manifest paths**: `r4-sc-37flash` and `r4-p1-37flash` manifests record detector/smoothing
  paths from the working checkout (`/private/tmp/sa_final/...`); the same R2b detector and
  smoothing artifacts are in the bundle under `results/runs/r2b-pilot/`.
- **Gemini 3.7 baselines**: `r3-vertex-3p7flash` is partial overall (2,170/2,700; B3 70/300).
  Only its complete H0/H2/H3/B1 arms (1,200 units) are used; B3 is not reported.
- **Value/policy protocol**: §4.7 uses the **R2b** detector, smoothing and pilot tasks with
  Gemini 3.7 Flash; the architecture study (Table 3) uses the **R2b** 500 train tasks; the
  main Qwen results are v2; Gemini 3.8 uses R2b. These choices are stated in §4.6, §4.7, §5.
- **"Held-out"**: the 300 r4 tasks are held out from the v2 detector; 112 of them appeared in
  v1 detector training (58 v1 held-out, 52 v1 evolution), as §3.4 states. The report therefore
  calls them "v2 held-out tasks".
- **GPU-hours**: report values (3.65, 4.78, 2.09) follow the repo's timed-step accounting
  (`COLAB_RUN.md`: 3.654 and 2.094; repo paper: 4.78, with 4.67 h wall span across shards).
  `summary.json` lists slightly smaller wall-clock estimates (3.5, 4.67, 1.94).

---

## 5. What `check_report.py` does and does not recompute

**Recomputes from raw/JSON:** Tables 1–4 (all rows, including the neural value row), Figure 2,
B2 any-of-five, P1 pass and paired differences, v2 detector macro/headline values, source-only
tokens, architecture rows, the matched E5 rerun (25 fits/arm, params, error TP/FP, bootstrap),
the v2 detector-LoRA metrics/error counts/bootstrap and the neural value pairwise metrics, value
caption counts and presence ρ, BigCodeBench pilot/held-out gaps and 7-task probe, source
confound and not-asked audit, error-question false alarms, informative-by-category, unsupported
literals, field-novelty table, uptake, critic probe, PDF body boundary.

**Token-checked only / quoted from named files:** Table 2 Holm p and CIs (from `confirmatory.json`);
r4 sensitivity, power and category sensitivity; model-swap per-condition movement; cost/token
totals; v1 pass/NoSolution counts are recomputable, but the 129/152 split and 165/87 guard counts
come from repo unit traces (not in bundle); Figure 1 scores/outcomes from repo unit traces.

**Reproduce in Colab:** `colab/00` (repo digits), `colab/01` (this check),
`colab/02` (architecture retrain), `colab/03` (value/P1 from raw), `colab/04` (harness smoke),
`colab/05` (full Qwen pilot).

---

## 6. Repository counterpart

The post-milestone studies were merged into the public repository `wish-driven-rsi/wish-driven-rsi`
(main) via PR #86 (merge commit `2ae29ed9`): `notebooks/final_detector.ipynb`,
`notebooks/final_value_policy.ipynb`, `notebooks/final_gemini_critic.ipynb`, `notebooks/README.md`
and the compact inputs `notebooks/{detector_oof.json,pilot_outcomes.json,pilot_qwen.npy}`.
`REPO_REPORT_CROSSWALK.md` maps each report table/figure to the merged repository files and
lists the few items that remain bundle-only (notably the Gemini token totals).


---

## 7. A100 robustness runs (returned 2026-12-17)

- **Matched E5 LoRA rerun** (`colab/06_e5_lora_audit.ipynb`, full mode; A100-SXM4-80GB; 25 fits
  per arm): `results/analysis/e5-matched/`. Head-only 0.6678 vs LoRA 0.6691 macro-F1 (paired
  bootstrap [−0.0393, +0.0440]); error behaviour TP/FP 7/20 vs 6/11; adapter params 1,339,392,
  head 2,307. The original E5+LoRA 0.678 vs 0.649 comparison is confounded by pooling/head
  training; both arms here use CLS pooling and identical head training.
- **v2 detector LoRA + neural value** (`colab/07_v2_lora_neural_value_a100.ipynb`, full mode;
  pinned commit `439297cd`): `results/analysis/v2-lora-value/`. v2 LoRA macro-F1 0.7865 (0.6442
  varying) vs frozen linear 0.8192 (0.6986); paired 3-label difference −0.054 [−0.093, −0.019];
  error F1 0.000 (0/71) vs 0.154 (6/71); 30 nested fits. Neural value pairwise 0.6134 (73/119),
  top-1 80.67%, mean selected 78.56% vs logistic 0.6471 (77/119), 80.67%, 78.33%.
- **Bootstrap note:** the archived v2 JSON stores [−0.0931, −0.0195] from the notebook's original
  resampling axis; an axis-corrected recomputation gives [−0.0935, −0.0194]. The report's
  [−0.093, −0.019] matches the archived interval and the difference does not affect any decision.
  The notebook's resampling axis is fixed in the current copy.
- Original E5 LoRA fits ran locally; the matched E5 rerun ran on an A100. The v2 run returned an
  A100 session archive; no held-out or evolution tasks were used in either run.
- **Raw archives:** the exact uploaded files (two result ZIPs, the A100 notebook ZIP and the E5
  notebook) are preserved in `results/analysis/a100-results/` with `SHA256SUMS.txt` and a
  `README.md` mapping each archive to the extracted files above.
