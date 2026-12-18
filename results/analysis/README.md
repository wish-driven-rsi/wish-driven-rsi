# Offline analyses

Regenerate with `make analysis`. Both analyses run on CPU, read only committed
artifacts, and write deterministic output (no timestamps). Rerunning them reproduces these
files byte-for-byte, and `tests/test_analysis_*.py` checks that.

| File | Produced by | What it shows |
| --- | --- | --- |
| `source_baseline.json` / `.md` | `python -m wishrec.analysis.source_baseline` | How much of the detector's out-of-fold ranking a source-only predictor reproduces. The predictor is the Laplace-smoothed per-source label rate on the same outer folds, which are recomputed and verified against the committed prior column. It also reports encoder AUROC within each source and after centring scores by source. Input: `results/detector-smoothed/cv_predictions.jsonl`. |
| `nosolution_causes.json` / `.md` | `python -m wishrec.analysis.nosolution_causes` | Why loop units ended without writing `solution.py` (explicit finish, truncated output, unparseable tool JSON, prose reply, …). It also counts units whose visible tests passed on the stub, and gives a pass@1 sensitivity check with harness-terminated units excluded. That check is descriptive only, not a corrected result. Input: `results/runs/r2b-pilot/units/`. |

Within-source AUROCs computed from only a handful of positives (for example 1 of 171) are
too noisy to interpret.

## Final-report studies (added December 2026)

These three subdirectories hold the modelling studies added for the final report. They were
produced by the standalone scripts in `scripts/` rather than by `make analysis`, and
`scripts/check_report.py` recomputes the paper's tables from them.

| Directory | Produced by | What it holds |
| --- | --- | --- |
| `arch-study/` | `scripts/arch_study_frozen.py`, `scripts/arch_study_lora.py`, `scripts/arch_finalize.py` (Colab A100, see `colab/02_detector_architecture_a100.ipynb`) | Detector architecture study on the 500 R2b train tasks: prior, TF-IDF, linear and MLP heads on Qwen3-Embedding-0.6B and EmbeddingGemma-2, linear and LoRA E5-base-v2. `metrics_final.json` (Table 3), `metrics_e5_base_v2_lora.json`, out-of-fold probabilities in `oof_probs_final.npz`. |
| `value-study/` | `scripts/value_analysis.py`, `scripts/p1_analysis.py` | Value-of-a-question predictors (ridge, logistic, pairwise ranker) cross-fitted on the single-category outcomes in `results/runs/r4-sc-37flash/`; `predictions.json` and `value_results.json` (Table 4), the learned policy's selections `selections_P1*.json` and its evaluation `p1_result.json` against `results/runs/r4-p1-37flash/`. |
| `critic-h5/` | `scripts/critic_h5.py` | Feasibility probe for the H5 edit critic: a ridge critic over condition descriptors and wish embeddings fitted to the nine Gemini 3.8 Flash pilot conditions (`results/runs/r3-vertex-3p8flash/`). |

## Optional A100 run: v2 LoRA detector and neural question value (added December 2026)

`v2-lora-value/` holds the output of `notebooks/07_v2_lora_neural_value_a100.ipynb` run in
full on an A100 (commit `439297cd`, seed 20261121). Both arms are negative: rank-8 LoRA on
Qwen3-Embedding-0.6B over the v2 train split reaches five-label macro-F1 0.787 (0.644 on the
three varying labels) against 0.819 (0.699) for the deployed frozen linear head, with a paired
task bootstrap on macro-F1 of [-0.093, -0.019]; the LoRA value regressor reaches pairwise
accuracy 0.613 against 0.647 for the 12-d PCA logistic model, with the same top-1
single-category pass (80.7%). These numbers are not in the report; they arrived after it was
finalised and are consistent with its conclusion that capacity is not the bottleneck.
