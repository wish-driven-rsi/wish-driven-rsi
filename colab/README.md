# Colab notebooks: verification and reproduction

Notebooks for checking that the final report is real and for retraining its trained
components. Nothing needs paid API calls.

**Paths.** Notebooks 01 and 03 define `BUNDLE = Path("/content/nlp4705_final_bundle")`, a
leftover name from standalone distribution. Inside this repo, point it at the repo root (the
directory that holds `colab/`, `scripts/` and `results/`), for example by cloning the repo and
setting `BUNDLE = Path("/content/wish-driven-rsi")`. Notebook 02 additionally reads
`colab/arch_inputs.json`, which is not committed here; regenerate it from the 500 smoothed R2b
train wishes (`results/runs/r2b-pilot/`) before running it.

1. **`00_milestone_repo_verify.ipynb`** (CPU, ~1 min): runs inside a clone of this
   repo (`wish-driven-rsi`; results committed). Verifies the repo's own numbers
   used in the report: r2b milestone, r3 v2 pilot, r4 300-task held-out (including capped-unit
   rule and Holm), r5 Qwen3-14B, and the v2 detector. Expected: r2b 62.3/52.0, H3 53.7/H2 44.3;
   r3 B1 66.3/H0 54.3 (+12.0); r4 B1 63.6/H0 57.6 (+6.0, Holm p=0.032); v2 detector 0.819/0.699.
2. **`01_verify_reported_digits.ipynb`** (CPU, ~1 min): run from the repo root. Runs
   `scripts/check_report.py`: recomputes Tables 1–4 from raw runs, checks the detector, audit
   and model-swap values, and asserts the 8-page body boundary (body ends p8; p9 Team
   contributions; total 11 pages with references). Expected `status: ok`, `body_pages: 8`.
3. **`02_detector_architecture_a100.ipynb`** (A100, ~5–10 min): retrains the architecture
   study in **Table 3** from `colab/arch_inputs.json` (not committed; the notebook expects it, see the note below) (the 500 smoothed R2b train wishes, the
   split on which the detector architecture study was run). Expected rows: Prior 0.577,
   TF-IDF 0.648, Qwen3 linear 0.654, Qwen3 MLP 0.638, Gemma linear 0.659, Gemma MLP 0.658,
   E5 linear 0.649, E5+LoRA 0.678. Optional extras: Qwen3+LoRA and Gemma+LoRA (not in Table 3).
   The deployed **v2** detector is verified in notebook 00.
4. **`03_value_policy_reproduce.ipynb`** (CPU, <1 min): run from the repo root. Recomputes the
   single-category outcomes (75.0/79.3/78.7/75.7 vs H0 76.3; gains −1.3/+3.0/+2.3/−0.7),
   Table 4, and P1 (81.3% vs H3 80.0%, +1.3 [−1.3,+4.3]; H2 83.7%; H0 76.3%).
5. **`04_harness_smoke_a100.ipynb`** (A100, ~15–25 min): clones the project repo
   (Colab secret `GITHUB_TOKEN` if private), starts vLLM Qwen3-8B-AWQ and runs three
   pilot tasks × (H0, H3, B3) × one sample. Expected: `mbppplus/749` fail/pass/fail;
   `bigcodebench/BigCodeBench/217` pass/pass/fail; `humanevalplus/HumanEval/46` all fail.
6. **`05_qwen_pilot_full_a100.ipynb`**: the full 100-task × 3-sample Qwen pilot
   notebook (~3.7 GPU-h).

What is not in a notebook: the Gemini runs (3.8 Flash full nine conditions on the R2b
protocol; 3.7 Flash SC/P1/value study) are API runs; their 2,700 + 1,200 + 300 unit traces and
`results.jsonl` are committed under `results/runs/`, and notebooks 01/03 verify them. The launchers are
`scripts/run_vertex_full.py` and `scripts/run_value_study.py`. Audit, source-baseline,
BigCodeBench-gap and model-swap analyses are committed JSON under `results/analysis-r3/`,
`results/analysis-r5/` and `results/analysis-bigcodebench/`.

The script `02_detector_architecture_a100.ipynb` uses the R2b train split because the
architecture sweep (Table 3) is on that split; the deployed v2 detector (0.819/0.699) is
checked in notebook 00.
