# What Does a Wish Leave Out?

[![CI](https://github.com/wish-driven-rsi/wish-driven-rsi/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/wish-driven-rsi/wish-driven-rsi/actions/workflows/ci.yml)
[![Paper](https://github.com/wish-driven-rsi/wish-driven-rsi/actions/workflows/paper.yml/badge.svg?branch=main)](https://github.com/wish-driven-rsi/wish-driven-rsi/actions/workflows/paper.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](.python-version)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Requirement recovery in wish-driven code agents. Columbia COMS 4705.

A wish-driven coding agent receives an intent and builds an artifact. When the wish leaves a
requirement implicit, the program can run, pass the tests the user remembered to mention, and
still violate what the user meant. This repository mechanically degrades public code
specifications into *wishes* by deleting fields, measures how much the deleted material costs
a ReAct coding agent, and studies two learning problems on top of that gap: a **silence
detector** that predicts which requirement categories a wish leaves implicit, and a
**value-of-a-question** model that predicts which clarification actually helps.

The extended measured report is [`paper/main.pdf`](paper/main.pdf) (source
[`paper/main.tex`](paper/main.tex); every number is mapped to its artifact in
[`paper/PROVENANCE.md`](paper/PROVENANCE.md) and recomputed by
`scripts/check_report.py`). The final 8-page COMS 4705 report is
[`paper/final/main.pdf`](paper/final/main.pdf) (source
[`paper/final/main.tex`](paper/final/main.tex); 11 pages including Team contributions on
page 9 and references on pages 9–11; report-to-repo map in
[`paper/final/REPO_REPORT_CROSSWALK.md`](paper/final/REPO_REPORT_CROSSWALK.md); the recovered
E5 LoRA audit is [`notebooks/e5_lora_audit.ipynb`](notebooks/e5_lora_audit.ipynb)). The
A100 robustness runs are appended to the report: the matched E5 rerun (`notebooks/e5_lora_audit.ipynb`
full mode; 0.668 vs 0.669, bootstrap [−0.039, +0.044]) and the v2 detector-LoRA + neural value
run (`notebooks/07_v2_lora_neural_value_a100.ipynb`; v2 LoRA 0.787 vs frozen 0.819; neural value
0.613 vs logistic 0.647 pairwise), with outputs under `results/analysis/e5-matched/` and
`results/analysis/v2-lora-value/`; `results/analysis/a100-results/` retains the exact uploaded
archives (result ZIPs, notebook ZIP, E5 notebook) with `SHA256SUMS.txt`. The
accepted milestone is [`paper/milestone/main.pdf`](paper/milestone/main.pdf), preserved
byte-identically under [`paper/milestone/submitted/`](paper/milestone/submitted/).

**Headline results.**

- *The specification gap is real.* On the 100 development tasks (v2 pipeline, `r3-pilot`,
  Qwen3-8B, three samples per condition) the full-specification ceiling B1 reaches 66.3%
  against 54.3% for the plain wish loop H0 (+12.0 pp, 95% CI [+4.7, +19.3]). The
  preregistered 300-task held-out run (`r4-heldout`) confirms about half of it: 63.6% against
  57.6% (+6.0 pp [+1.7, +10.6], Holm p = 0.032). Swapping in Qwen3-14B (`r5-qwen14b`) leaves
  the gap at +12.3 pp.
- *Clarification does not recover it.* Targeted (H3) and generic (H2) questions sit within
  noise of H0 in the pilot and held-out runs; the earlier R2b harms and the H3 > H2 gain do not
  reproduce under v2. With Gemini 3.8 Flash on the R2b inputs (`r3-vertex-3p8flash`) there is
  no conclusive gap at all (B1 72.7% against H0 75.7%, -3.0 pp [-10.0, +3.3]).
- *Detector capacity is not the bottleneck.* The deployed frozen Qwen3-Embedding-0.6B linear
  head reaches five-label macro-F1 0.819 (0.699 on the three varying labels). The architecture
  study (`results/analysis/arch-study/`) compares prior, TF-IDF, linear and MLP heads on two
  encoders, and LoRA fine-tuning of E5-base-v2: E5 + LoRA reaches 0.678 three-label macro-F1
  (0.649 for E5 linear; Qwen3 linear 0.654, TF-IDF 0.648), but a matched A100 rerun with
  identical CLS pooling and head training gives 0.668 without adapters vs 0.669 with them.
  On the v2 split, rank-8 LoRA on Qwen3-Embedding-0.6B falls to 0.787 (0.644 varying) against
  0.819 (0.699) for the frozen linear head; error F1 drops from 0.154 to 0.000. MLP heads raise
  examples AUROC but lower macro-F1, and no model fixes the weak error-behaviour label.
- *Presence is not value.* Single-category runs on Gemini 3.7 Flash (`r4-sc-37flash`) show
  that a category's predicted presence correlates only weakly with the gain from asking about
  it (Spearman rho = 0.07). A learned question policy trained on those outcomes
  (`r4-p1-37flash`) passes 81.3% against 80.0% for fixed H3 (+1.3 pp [-1.3, +4.3]) and does
  not reach generic H2 (83.7%). A neural value regressor on (wish + stub + category question)
  reaches 0.613 pairwise vs 0.647 for the 12-d PCA logistic (top-1 80.7% for both).

Full tables: the paper, [`results/runs/r3-pilot/`](results/runs/r3-pilot/),
[`results/runs/r4-heldout/`](results/runs/r4-heldout/) and section 6 below. The earlier v1
measurement (R2b: B1 62.3%, H0 52.0%) is kept under
[`results/runs/r2b-pilot/`](results/runs/r2b-pilot/).

## Quickstart

Steps 1–3 need Python 3.12 and [`uv`](https://docs.astral.sh/uv/). Step 4 needs a Colab
A100, and step 5 needs a TeX distribution. The measured pilot is the one step that cannot be
reproduced without a GPU.

### 1. Clone, install, test

```bash
git clone https://github.com/wish-driven-rsi/wish-driven-rsi.git
cd wish-driven-rsi
uv sync --frozen
make test
```

`make test` is CPU-only, needs no network after the environment is installed, and covers the
data pipeline, harness, detector, report and committed-artifact checks. The artifact checks
read the committed files under `results/`; they do not download datasets or call a model.

### 2. Rebuild the levels

```bash
make levels
```

The pinned raw files and the materialized tasks are **committed under `data/`**, so
`make levels` verifies them locally and needs no dataset network; it downloads only if a raw
file is missing (see `data/README.md`). It parses the specifications, validates every
canonical solution against visible and hidden tests, and writes the committed level artifact.
The default `inputs_only` visible-test mode is the corrected protocol used by the committed
levels. The run keeps 1,100 tasks of 1,682 source rows (1,651 parsed, 1,549 validated) in
666 seconds on eight cores; the 133 exclusions are 31 parse, 86 visible-test and 16
hidden-test failures. The data lives in `data/raw/` (three pinned files),
`data/derived/levels/` (4,400 files for 1,100 tasks) and `data/manifest.json`;
`data/cache/validation/` and `data/raw/_hf-cache/` stay gitignored.

Confirm the committed task artifact:

```bash
sha256sum results/levels/tasks.jsonl    # e4cf7564b38e17c040b8a37837c4757a8b5d4045791a1621331c91a15cd36436
```

**Platform caveat.** The committed levels were validated on macOS arm64. Canonical-solution
validation depends on the installed libraries and platform, so on Linux `make levels` can
validate a different task set (a clean Ubuntu/WSL2 run took about 22 minutes on a loaded
machine and kept 1,557 tasks, not 1,549). The build then stops with `refusing to overwrite
results/levels/tasks.jsonl: the split would change` and leaves the committed files untouched;
this is the intended guard, not a broken checkout. To verify the committed levels on any
machine, use the `sha256sum` check below and
`PYTHONPATH=src .venv/bin/python -m wishrec.materialize --protocol v1 --check-only`, which
does not re-validate.

`manifest.json` records the counts and `parsing.visible_tests = inputs_only`. Its
`created_at`, git and timing fields are provenance from the committed build, so a clean
rebuild reproduces the task hash and counts but not the manifest or stats bytes.

On macOS, use `shasum -a 256` instead of `sha256sum`. `make levels VISIBLE_TESTS=full`
rebuilds the older full-mode visible tests; the committed levels are inputs-only.

The v2 levels (parser protocol v2, stable per-task split v2; see issue #34) are built
beside the v1 levels and never overwrite them:

```bash
make levels-v2        # writes results/levels-v2/ and data/derived/levels-v2/
make levels-v2 VALIDATED_FROM=results/levels-v2/manifest.json   # reuse recorded validation
```

The v2 manifest records `parsing.parse_protocol`, `split.split_version` and the full
`validated_task_keys` set. `--validated-from` (the `VALIDATED_FROM` variable) feeds that set
back in, so a rebuild on another machine reproduces the same tasks without depending on
which validation libraries it has installed. `python -m wishrec.materialize --protocol v2
--tasks results/levels-v2/tasks.jsonl --derived data/derived/levels-v2 --check-only`
verifies the v2 derived files. The smoothing step and the runner take `--levels
results/levels-v2` to run on them; v1 stays the default.

### 3. Detector

The final detector artifact is [`results/detector-smoothed/`](results/detector-smoothed/):
a frozen Qwen3-Embedding-0.6B encoder with a five-label linear head, refit on the 500
smoothed train wishes and evaluated five-fold out of fold. Two labels are constant on the 500
train tasks, so the usable ranking metrics are constraints AUROC 0.952, error-behaviour AUROC
0.744 and examples AUROC 0.632; macro-F1 is 0.792 (0.654 over the three varying labels).
The artifact contains `model.json`, `metrics.json`, `manifest.json`, `cv_predictions.jsonl`
and `report.md`.

Refit it on CPU from the committed smoothed wishes (the encoder is downloaded once and never
trained):

```bash
make detector-smoothed
```

The earlier raw-label detector artifact remains under [`results/detector/`](results/detector/)
for provenance; the final paper reports the smoothed refit.

### 4. The A100 runs (r3 primary, R2b earlier)

The primary run is `r3-pilot` (v2 pipeline, details below); the earlier v1 run, R2b, used one Colab
**A100-SXM4-40GB** session: 2,700/2,700 units on the
100-task development split, three samples per condition, 2.902 GPU-hours, 19.36M tokens and
$0 paid API. The executed notebook is
[`results/runs/r2b-pilot/colab_a100_vllm.ipynb`](results/runs/r2b-pilot/colab_a100_vllm.ipynb);
the operator runbook is [`COLAB.md`](COLAB.md), and the short Colab runbook is
[`notebooks/colab_a100_vllm.txt`](notebooks/colab_a100_vllm.txt). The clean notebook is
[`notebooks/colab_a100_vllm.ipynb`](notebooks/colab_a100_vllm.ipynb) and the Colab copy
lives at <https://colab.research.google.com/drive/1cU_m5_HG8g9LzKzIhVtudr174CZdt3FJ?usp=sharing>.

The v2 re-run, `r3-pilot` (2,700/2,700 units, 3.65 GPU-hours counting every timed notebook
step; R2b's 2.902 h counted the shards only, see `gpu_time.json`), has its own notebook,
[`notebooks/colab_a100_r3.ipynb`](notebooks/colab_a100_r3.ipynb), with the same model, vLLM
version, serving flags and sampling as R2b. Its operator steps are in the
[r3 (v2) run](COLAB.md#r3-v2-run) section of `COLAB.md`.

The final held-out evaluation, `r4-heldout`, is preregistered in
[`docs/preregistration-heldout.md`](docs/preregistration-heldout.md). It runs from
[`notebooks/colab_a100_r4_heldout.ipynb`](notebooks/colab_a100_r4_heldout.ipynb) through
the guarded `runner final` subcommand: 300 tasks × 5 conditions × 3 samples, with the
frozen v2 detector. Its operator steps are in the
[Held-out evaluation (r4)](COLAB.md#held-out-evaluation-r4) section of `COLAB.md`. Its
results are in [`results/runs/r4-heldout/`](results/runs/r4-heldout/): the preregistered
analysis in `confirmatory.md` confirms the specification gap (B1 − H0 = +6.0 pp
[+1.7, +10.6], Holm p = 0.032) but none of the other three primary contrasts.

An exploratory, not preregistered model swap, `r5-qwen14b`, is prepared but not yet run. It
repeats the r3 pilot design on the five primary conditions with `Qwen/Qwen3-14B-AWQ` as the
generator (and so as the stakeholder simulator and H3 self-check). It reuses the r3 smoothed
wishes and the frozen v2 detector:
[`notebooks/colab_a100_r5_model_swap.ipynb`](notebooks/colab_a100_r5_model_swap.ipynb) and the
[Exploratory model swap (r5)](COLAB.md#exploratory-model-swap-r5) section of `COLAB.md`.

The committed primary run is [`results/runs/r3-pilot/`](results/runs/r3-pilot/) (smoke check
in [`results/runs/r3-smoke/`](results/runs/r3-smoke/)); the earlier v1 run is
[`results/runs/r2b-pilot/`](results/runs/r2b-pilot/). Each holds the 2,700 unit
traces, `results.jsonl`, `summary.json`, `report.md`, the paired bootstrap, the smoothed
wishes, the detector refit, the 45-unit plumbing dry run, the executed notebook and the
provenance files. A CPU-only fake-endpoint verification of the same pipeline is committed as
[`results/runs/r2b-local-dry-run/README.md`](results/runs/r2b-local-dry-run/README.md) and can
be rerun with:

```bash
uv run python scripts/local_fake_dry_run.py
```

The same script checks the r3 (v2) path with `--levels results/levels-v2 --run-id
r3-local-dry-run --samples 3 --output-dir .local-dry-run-r3`. Its summary is
[`results/runs/r3-local-dry-run/README.md`](results/runs/r3-local-dry-run/README.md).

A unit that overflows the 16k context window ends as a context cap and is scored on its
final workspace, like the turn cap. Run directories made before that rule (including the
raw r3 pilot) recorded those units as `api_error`; `python -m wishrec.harness.reclassify`
relabels them (module documented in [`ARCHITECTURE.md`](ARCHITECTURE.md)).

The actual GPU generations are the one non-reproducible-without-GPU step. Everything else —
the levels, the detector refit, the report, the bootstrap and the local dry run — runs on CPU.

### 5. The paper

[`paper/milestone/main.pdf`](paper/milestone/main.pdf) is the accepted final milestone; its
source is the corrected final text in [`paper/milestone/main.tex`](paper/milestone/main.tex).
It compiles against the repository's [`paper/neurips_2019.sty`](paper/neurips_2019.sty) and
[`paper/references.bib`](paper/references.bib) to exactly 3 pages: a 2-page body plus
references on page 3. From `paper/milestone/` (the leading `.` matters: with `..:` alone,
TeX resolves `main.tex` to the extended report in `paper/`):

```bash
TEXINPUTS=.:..: BIBINPUTS=.:..: pdflatex -interaction=nonstopmode main.tex
TEXINPUTS=.:..: BIBINPUTS=.:..: bibtex main
TEXINPUTS=.:..: BIBINPUTS=.:..: pdflatex -interaction=nonstopmode main.tex
TEXINPUTS=.:..: BIBINPUTS=.:..: pdflatex -interaction=nonstopmode main.tex
```

A rebuild reproduces the same pages and body text, but the reference list can differ from the
committed `paper/milestone/main.pdf`, which was compiled before the later `paper/references.bib`
corrections (for example the ClarifyGPT and NeurIPS volume entries); PDF bytes also differ
because pdfLaTeX embeds timestamps.

The final report [`paper/main.pdf`](paper/main.pdf) is compiled from
[`paper/main.tex`](paper/main.tex) in `paper/` with the same pdfLaTeX/BibTeX sequence. It
includes the generated tables `paper/tables_conditions.tex`, `tables_arch.tex` and
`tables_value.tex`. [`paper/PROVENANCE.md`](paper/PROVENANCE.md) maps every reported number
to its source file. To recompute every table, figure and headline number from `results/` and
check the 8-page body boundary (the PDF must exist; the expected output ends with
`"status": "ok"`):

```bash
PYTHONPATH=src uv run python scripts/check_report.py
```

### 6. Final-report studies (Gemini runs, analyses, Colab)

The final report adds four runs, three analyses and a set of Colab notebooks. The Gemini runs
are API runs through Vertex AI; their unit traces and `results.jsonl` are committed, so every
number is recomputable on CPU.

| Run | Content |
| --- | --- |
| `results/runs/r3-vertex-3p8flash/` | Gemini 3.8 Flash, nine conditions, 100 tasks × 3 samples, on the older R2b levels, wishes and detector. |
| `results/runs/r3-vertex-3p7flash/` | Gemini 3.7 Flash baselines H0, H2, H3, B1 (1,200 units used); the partial B3 arm is unused. |
| `results/runs/r4-sc-37flash/` | Single-category conditions SC_SIG, SC_EX, SC_CON, SC_ERR on Gemini 3.7 Flash. |
| `results/runs/r4-p1-37flash/` | Learned question policy P1 on Gemini 3.7 Flash. |

| Analysis | Content |
| --- | --- |
| `results/analysis/arch-study/` | Detector architecture study on the 500 R2b train tasks: prior, TF-IDF, linear and MLP heads on Qwen3-Embedding-0.6B and EmbeddingGemma-2, linear and LoRA E5-base-v2. |
| `results/analysis/value-study/` | Value-of-a-question predictors (ridge, logistic, pairwise ranker), P1 selections and results. |
| `results/analysis/critic-h5/` | Ridge critic feasibility probe for the H5 harness-evolution idea. |

Scripts (run from the repo root with `PYTHONPATH=src`): `run_vertex_full.py` launches the nine
conditions on Gemini; `run_value_study.py` runs the SC and P1 conditions; `value_analysis.py`
and `p1_analysis.py` write the value-study files; `arch_study_frozen.py`,
`arch_study_lora.py` and `arch_finalize.py` run the architecture study; `critic_h5.py` writes
the critic probe; `check_report.py` verifies the report.

**Gemini endpoint settings.** The harness reaches Gemini through its OpenAI-compatible
endpoint. Set `VLLM_BASE_URL`, `VLLM_API_KEY` and `VLLM_MODEL` (or the `VLLM_FRONTIER_*`
equivalents) as for vLLM, plus:

- `VLLM_SEND_SEED=false` (or `VLLM_FRONTIER_SEND_SEED=false`) omits the OpenAI sampling seed,
  which Gemini's endpoint does not accept.
- `VLLM_ENABLE_THINKING=none` omits vLLM's `chat_template_kwargs` entirely.
- Tool calls replay Gemini's `extra_content` thought signatures on later turns.

`scripts/run_vertex_full.py` sets these itself and refreshes the gcloud OAuth token.

**Colab.** [`colab/`](colab/) holds six notebooks (milestone verification, reported-digit
check, detector architecture retrain, value-policy recomputation, harness smoke test, full
Qwen pilot) and `arch_study_colab_lib.py`; see [`colab/README.md`](colab/README.md).

## Development

`make check` runs the Python checks CI runs: ruff lint and format check, mypy and the tests.
`make format` applies fixes. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for setup, pre-commit
hooks and commit conventions, and [`ARCHITECTURE.md`](ARCHITECTURE.md) for the module layout
and data flow.

## What is committed vs regenerated

| Path | Status | Notes |
| --- | --- | --- |
| `results/levels/` | committed | Rebuilt by `make levels` (inputs-only mode); pinned sources and hashes in `manifest.json`. |
| `results/detector/` | committed | Earlier raw-label detector artifact; not used by the final result. |
| `results/detector-smoothed/` | committed | Final detector refit on the committed smoothed train wishes; reproducible with `make detector-smoothed`. |
| `results/levels-v2/` | committed | v2 levels (new split; its held-out set shares only 58 of 300 tasks with v1). |
| `results/detector-smoothed-v2/` | committed | v2 detector refit (macro-F1 0.819) used by r3. |
| `results/analysis-r3/` | committed | Analyses of the r3 run. |
| `results/analysis-bigcodebench/` | committed | Exploratory, post hoc: where B1's BigCodeBench advantage over H0 comes from (r3 pilot and r4 held-out). |
| `results/runs/r3-pilot/` | committed | Primary measured GPU run (v2): 2,700 unit traces, summary, bootstrap, GPU time. |
| `results/runs/r3-smoke/` | committed | Smoke check preceding the r3 pilot. |
| `results/runs/r2b-pilot/` | committed | Earlier v1 GPU run; kept as the first measurement. |
| `results/runs/r2b-local-dry-run/` | committed | CPU-only fake-endpoint verification summary; its `.local-dry-run` output is gitignored. |
| `results/runs/r3-local-dry-run/` | committed | The same check on the v2 levels (r3 path); its `.local-dry-run-r3` output is gitignored. |
| `results/runs/r3-vertex-3p8flash/`, `r3-vertex-3p7flash/`, `r4-sc-37flash/`, `r4-p1-37flash/` | committed | Gemini API runs for the final report, with unit traces and `results.jsonl`; not reproducible without Vertex access and a paid quota. |
| `results/analysis/{arch-study,value-study,critic-h5}/` | committed | Architecture, value-of-a-question and H5 critic analyses; produced by the matching `scripts/` files. |
| `colab/` | committed | Verification and reproduction notebooks. |
| `paper/tables_*.tex`, `paper/PROVENANCE.md` | committed | Generated report tables and the number-to-source map. |
| `data/raw/`, `data/derived/levels/`, `data/manifest.json` | committed | Pinned benchmark files and the materialized visible/hidden tests; `make levels` verifies them and `python -m wishrec.materialize --check-only` checks their hashes. |
| `data/cache/`, `data/raw/_hf-cache/` | regenerated | Gitignored validation and download caches. |
| `.venv/` | regenerated | Created by `uv sync --frozen`. |

The only steps that require a GPU are the pilot runs themselves, r3 and the earlier R2b (vLLM serving Qwen3-8B-AWQ). The
committed traces make their analysis reproducible, and the local fake-endpoint dry run checks
the same harness path without a GPU. The Qwen runs use no paid API. The Gemini runs listed
above were paid Vertex AI calls; their committed traces make them reproducible offline.

## Conditions

The nine conditions share the tasks, tools, visible tests and twelve-turn cap: B1 (full L0
specification, ceiling), H0 (plain wish loop), H1 (acceptance tests first), H2 (generic
clarification), H3 (detector-targeted clarification), H4 (five sibling functions with
doctests), B2 (five direct samples instead of questions), B3 (one call, wish and stub only),
and H3⁻ (H3's questions with the answers withheld). H5, offline harness evolution, remains
future work (a ridge-critic feasibility probe is in `results/analysis/critic-h5/`). The value study adds
single-category conditions SC_SIG, SC_EX, SC_CON and SC_ERR (the H3 loop with only one
requirement category asked up front: signature, examples, constraints, error behaviour) and P1,
the learned policy that asks the top categories ranked by a logistic value model. They run
with `scripts/run_value_study.py` on Gemini 3.7 Flash, not through `runner`. A loop unit whose conversation outgrows the model's context window ends at that
point like the turn cap (`context_cap_hit`) and is scored on its final workspace.

## Repository layout

```
src/wishrec/            level builder, parser, datasets, artifacts
src/wishrec/harness/    ReAct loop, tools, conditions, stakeholder, vLLM client, runner
src/wishrec/detector/   frozen encoder, linear head, calibration, policy, evaluation
notebooks/              A100 run notebooks, plus detector, value-policy and Gemini-critic study
                        notebooks with their data (see notebooks/README.md)
results/                levels (v1, v2), detectors, Qwen and Gemini runs, analyses, dry runs
colab/                  verification and reproduction notebooks (see colab/README.md)
scripts/                dry run, Gemini launchers, final-report analyses, check_report.py
paper/milestone/        accepted final milestone; submitted/ preserved byte-identically
paper/main.pdf          final report (tables_*.tex inputs; PROVENANCE.md maps numbers to files)
PLAN.md                 final milestone plan and verification
PROJECT.md              data, harness, detector and pilot design
ARCHITECTURE.md         module boundaries and data flow
CONTRIBUTING.md         developer setup, checks and conventions
.github/                CI workflows, Dependabot, issue and PR templates
COLAB.md                full operator runbook for the A100 run
paper/operationalization-notes.md  disclosed protocol limitations
```
