# What Does a Wish Leave Out? — final report (superset of the milestone repo's extended study)

This bundle contains the final 8-page-body report and the artifacts behind every number in
it. The report is a **superset of the milestone repository's extended study** plus the
additional modeling work: it reports the v2 pilot (r3), the preregistered 300-task held-out
evaluation (r4), the Qwen3-14B model swap (r5), the v1 measurement artifact (R2b), the v2
detector and source-only baseline, the clarification audit and the BigCodeBench gap analysis
(all from `wish-driven-rsi`), and adds the Gemma 3.8 Flash nine-condition replication, a
three-label detector architecture study (MLP, LoRA, EmbeddingGemma-2, E5; on the R2b train
split), value prediction and a learned question policy (Gemini 3.7 Flash), and a learned
H5 edit-critic design with a feasibility probe.

- Report: `paper/main.pdf` (8-page body + Team contributions and references after body).
  Source: `paper/main.tex`, `paper/tables_*.tex`, `paper/references.bib`.
- Code-only submission zip (≤1 MB, no data/checkpoints): `../COMS4705_final_code.zip`
  (441 KB; `src/`, `notebooks/`, `new_study_scripts/`, `colab/`, README, pyproject,
  requirements files, docs). The 54 MB bundle below is for reproduction/verification, not the
  code submission.
- Repository copies: [`paper/final/`](https://github.com/wish-driven-rsi/wish-driven-rsi/tree/main/paper/final)
  and [`notebooks/e5_lora_audit.ipynb`](https://github.com/wish-driven-rsi/wish-driven-rsi/blob/main/notebooks/e5_lora_audit.ipynb)
  in `wish-driven-rsi/wish-driven-rsi`, added in PR #91 (merged as `d7fd1b38`; all checks
  green), then updated by PR #92 (`439297cd`, intuition-first openers to `paper/final/main.tex`
  and `main.pdf`; E5 details and Team contributions retained). The same package is in
  `yb2630/superagent` (`paper/final/`, PR #67, merged as `bb277ee3`). This revision adds the
  A100 robustness results (matched E5 rerun, v2 detector LoRA, neural value model) and the
  evidence-balanced Team contributions; both repositories link the final report from their
  root README.
- Local `paper/main.tex` and `paper/main.pdf` mirror `wish-driven-rsi` main's `paper/final/`
  (A100 robustness revision); the artifact bundle matches them (`check_report.py` passes).
- E5 LoRA recovery and A100 reruns: the recovered per-task prediction matrix is
  `results/analysis/arch-study/oof_probs_e5_base_v2_lora.npz` (audit: `colab/06_e5_lora_audit.ipynb`).
  The archived E5 LoRA fits ran locally; the controlled matched rerun (25 fits/arm on an A100
  80GB) is in `results/analysis/e5-matched/`, and the v2 detector-LoRA + neural value run is in
  `results/analysis/v2-lora-value/`. `check_report.py` verifies all three.
- **A100 robustness results (returned 2026-12-17):**
  - Matched E5 rerun (identical CLS pooling/head training): 0.668 without adapters vs 0.669 with
    LoRA; paired 3-label macro-F1 difference +0.001, bootstrap [−0.039, +0.044]; error F1 0.125
    vs 0.118. The original E5+LoRA 0.678 vs 0.649 advantage is pooling/head training, not adaptation.
  - v2 detector: rank-8 LoRA on Qwen3-Embedding-0.6B reaches macro-F1 0.787 (0.644 varying) vs
    0.819 (0.699) for the frozen-linear head; paired difference −0.054 [−0.093, −0.019]; error
    F1 0.000 (0/71) vs 0.154 (6/71). The deployed v2 detector remains linear.
  - Neural value regressor (rank-8 LoRA on wish+stub+question): pairwise 0.613 (73/119), top-1
    80.7%, mean selected 78.6% vs 0.647 (77/119), 80.7%, 78.3% for the 12-d PCA logistic.
  - Caveats: LoRA hyperparameters are fixed (2 epochs detector, 3 value); the v2 comparison uses
    the deployed 600-step linear baseline; the value study uses R2b-smoothed pilot wishes.
- Underlying artifacts:
  - from the milestone repo: `results/runs/{r3-pilot, r4-heldout, r5-qwen14b, r2b-pilot}/`,
    `results/runs/r3-pilot/smoothing/`, `results/detector-smoothed-v2/`,
    `results/analysis-r3/`, `results/analysis-r5/`, `results/analysis-bigcodebench/`,
    `results/levels-v2/{stats.json,manifest.json}`;
  - from the new studies: `results/runs/{r3-vertex-3p8flash, r4-sc-37flash,
    r4-p1-37flash}/` (with unit traces), `results/runs/r2b-pilot/` and
    `results/analysis/{arch-study, value-study, critic-h5, e5-matched, v2-lora-value, a100-results}/`,
    `results/analysis-r5/` (model swap), plus the earlier `r3-vertex-3p7flash` baselines.
  - Unit traces for r3/r4/r5 are omitted for size; they are in the public milestone repo
    (`github.com/wish-driven-rsi/wish-driven-rsi`). Audit, source-baseline, BigCodeBench,
    model-swap and confirmatory analyses are included as JSON.
- Number provenance: `PROVENANCE.md` maps every table, figure and headline number to its raw
  run/analysis file(s); it also notes the few v1 unit-level counts that live in the public
  repo's unit traces.
- Repository crosswalk: `REPO_REPORT_CROSSWALK.md` records the merged GitHub PR #86 and where
  each report number is found in the repository.
- Verification: `python3 scripts/check_report.py` recomputes Tables 1–4 (including the neural
  value row), Figure 2, B2 any-of-five, P1, the audit/BigCodeBench/critic values, the matched
  E5 rerun (25 fits/arm, params, error TP/FP, bootstrap), the v2 LoRA metrics/bootstrap and the
  neural value metrics, and checks the 8-page body boundary.
- Launchers/scripts: `scripts/run_vertex_full.py`, `run_value_study.py`, `p1_analysis.py`,
  `value_analysis.py`, `arch_study_frozen.py`, `arch_study_lora.py`, `arch_finalize.py`,
  `critic_h5.py`, `check_report.py`.
- Colab: `colab/README.md` — `00` verifies the milestone repo's own digits; `01` verifies
  this report's digits; `02` retrains the architecture study (R2b train inputs); `03`
  recomputes value/policy; `04`/`05` run/smoke the harness; `05` is the full proven Qwen
  pilot notebook; `06` is the E5 audit + optional matched rerun; `07` is the v2 LoRA +
  neural value run (A100 results returned and archived).
- Headline digits: v2 pilot B1 66.3% vs H0 54.3% (+12.0); held-out B1 63.6% vs H0 57.6%
  (+6.0, Holm p=0.032), P2–P4 not confirmed; r5 Qwen3-14B gap +12.3; v2 detector 0.819/0.699;
  R2b architecture E5+LoRA 0.678 (matched rerun 0.668 vs 0.669), EmbeddingGemma-2 linear 0.659,
  Qwen3 linear 0.654; v2 LoRA 0.787 vs frozen 0.819; value presence rho=0.07, logistic
  pairwise 0.647, neural value 0.613 (73/119; top-1 80.7% vs 80.7%; mean selected 78.6% vs
  78.3%), P1 81.3% vs H3 80.0% (inconclusive), H2 83.7%; Gemini 3.8 (R2b) B1−H0 −3.0,
  H3−H3 +6.7; H5 probe 78.0% vs 80.7%.
