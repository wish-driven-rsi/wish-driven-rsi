# Architecture

This document describes how the code is organised and how data moves through it. For the
experimental design (fields, levels, conditions, results) see [`PROJECT.md`](PROJECT.md).

## Pipeline overview

```
 pinned benchmarks          R0: data foundation            R1/R2: harness + pilot
┌──────────────────┐   ┌───────────────────────────┐   ┌──────────────────────────────┐
│ HumanEval+       │   │ datasets → parse →        │   │ conditions → loop (ReAct)    │
│ MBPP+            │──▶│ validate → split → levels │──▶│   ↕ tools  ↕ stakeholder     │
│ BigCodeBench     │   │ → artifacts               │   │ → hidden-test evaluation     │
└──────────────────┘   └─────────────┬─────────────┘   │ → report → bootstrap         │
     data/raw/                       │                 └──────────────▲───────────────┘
                                     ▼                                │ question policy
                         results/levels/ (committed)   ┌──────────────┴───────────────┐
                                     │                 │ detector: frozen encoder +   │
                                     └────────────────▶│ linear head → calibration →  │
                                                       │ policy                       │
                                                       └──────────────────────────────┘
                                                        results/detector-smoothed/
```

1. **R0 data foundation** (`make levels`, `wishrec.build`) downloads three pinned,
   checksum-verified benchmarks, parses each specification into five fields, validates every
   canonical solution against derived visible and hidden tests, draws a deterministic
   source-stratified split, and writes the L0–L3 levels plus a manifest of hashes.
   `make levels-v2` runs the same pipeline with parser protocol v2 and the stable split
   (`--protocol v2 --split-version 2`) into `results/levels-v2/`; its manifest records the
   protocol, split version and validated task keys, and `--validated-from` reuses them so
   the build does not depend on the machine's installed libraries. `--pinned-pilot` pins the
   v2 pilot to the v1 pilot tasks (see `data/README.md`).
2. **Detector** (`make detector-smoothed`, `wishrec.detector.train`) embeds the train wishes
   with a frozen Qwen3-Embedding-0.6B encoder on CPU, fits a five-label linear head, calibrates
   it with Platt scaling under cross-validation, and writes a model plus metrics.
3. **Harness and pilot** (`wishrec.harness.runner`) runs each development task under nine
   conditions against an OpenAI-compatible vLLM endpoint, evaluates the final solution on the
   hidden tests in a fresh workspace, and aggregates pass@1, recovery and paired bootstrap
   intervals. `--levels results/levels-v2` (runner and smoothing) reads the v2 records and
   the derived tests named by that manifest's `artifacts.derived_dir`; the run manifest
   records the levels paths and SHA-256s, a run directory is not resumed on other levels,
   and the report reads the levels its run recorded.

## Packages and module boundaries

### `src/wishrec/` — R0 data foundation

| Module | Responsibility |
| --- | --- |
| `config.py` | Pinned sources, paths and milestone constants. |
| `datasets.py` | Pinned, checksum-verified downloads and row loading. |
| `parse.py` | Mechanical parsing of the three benchmarks into the five fields. |
| `validate.py` | Canonical-solution validation against visible and hidden tests. |
| `split.py` | Deterministic task selection and the 500/200/300 + 100 split. |
| `levels.py` | Level construction (L0–L3 and single-field drops). |
| `artifacts.py` | Record serialisation, artifact writing and invariant checks. |
| `materialize.py` | Regenerates and hash-checks `data/derived/levels` (committed) from the level records (`--protocol v2` for the v2 levels). |
| `smoothing.py` | Smoothed-L3 artifact produced by the R2 GPU run. |
| `build.py` | CLI entry point that runs the R0 pipeline end to end. |

### `src/wishrec/detector/` — silence detector

`data` loads the train split; `encoder` wraps the frozen embedding model (lazy, CPU-only);
`head` is the linear BCE + L2 head; `cv` and `calibration` run five-fold cross-validation
with inner-fold model selection and Platt calibration; `metrics` and `baselines` evaluate it;
`policy` turns calibrated probabilities into H3 question choices; `trained` loads a fitted
model for inference; `train` is the CLI entry point.

### `src/wishrec/harness/` — ReAct harness

`conditions` defines the nine conditions; `loop` runs the ReAct loop and the direct-sample
conditions; `tools` implements the four agent tools; `execution` runs generated code in a
subprocess with a scrubbed environment and timeouts; `stakeholder` simulates the user from the
L0 specification; `llm` is the OpenAI-compatible client with native and text tool transports (tool calls
replay Gemini's `extra_content` thought signatures); `config` holds `EndpointConfig`, which
reads `VLLM_*` and `VLLM_FRONTIER_*` variables: `SEND_SEED=false` omits the OpenAI sampling
seed (Gemini's OpenAI-compatible endpoint rejects it) and `ENABLE_THINKING=none` omits vLLM's
`chat_template_kwargs`;
`prompts` keeps every prompt template in one place; `runner` is the resumable CLI;
`report` and `bootstrap` aggregate results; `endpoint_check` probes an endpoint before a run.
A loop unit ends at the twelve-turn cap (`turn_cap_hit`), at a context-length overflow
(`context_cap_hit`; a budget cap, not an `api_error`), or on an explicit finish; only other
endpoint errors set `api_error` and leave the unit missing until a resume re-runs it.
`reclassify` converts the overflow `api_error` units of run directories made before the
context cap into context-cap units.

The single-category conditions (SC_SIG, SC_EX, SC_CON, SC_ERR) and the learned policy P1 are
not in `conditions`; `scripts/run_value_study.py` builds them on the H3 loop (targeted
prepass, requirements block, self-check repair) and shares the Vertex client with
`scripts/run_vertex_full.py`.

The 300 held-out tasks are used only once, by the preregistered final evaluation
([`docs/preregistration-heldout.md`](docs/preregistration-heldout.md)). `smoke`, `pilot` and
`run` refuse `--split heldout`, and `run_units`/`smooth_tasks` refuse held-out tasks that come
without a preregistration. The only entry points are `runner final` and `smoothing --splits
heldout`, both behind `--confirm-heldout --preregistration PATH`. `heldout` holds their
guards and frozen defaults: run id `r4-heldout`, five conditions, three samples, seed
20261204. `final` requires the levels and the detector path plus its SHA-256, and the
preregistration must name all three values. The preregistration's SHA-256 enters the run
config, so a changed preregistration, a different config or `--force` on an existing run
directory is refused. The run id must appear as the complete backtick-delimited identifier
(`` `r4-heldout` ``), not as a substring. The held-out wishes are smoothed once with the r3
procedure: held-out smoothing records its preregistration before the first endpoint call,
resumes only under the same preregistration SHA-256 and refuses `--force` (as does a forced
train/pilot run aimed at a directory of held-out wishes). The v2 detector is reused frozen.

### `src/wishrec/analysis/` — offline analyses

CPU-only analyses of committed artifacts that write `results/analysis/` (`make analysis`):
`source_baseline` compares the detector with a source-only predictor on the same folds, and
`nosolution_causes` classifies why pilot loop units ended without a solution.
`clarification` audits the r3 pilot's clarification conditions with lexical measures
(question categories, stakeholder-answer fidelity against L0, answer uptake by H3 vs DISCARD,
and the per-category gap) and writes `results/analysis-r3/clarification.{json,md}`.
`bigcodebench_gap` (exploratory, post hoc) parses the hidden-test failures of H0 on the
BigCodeBench tasks where B1 beats H0 in the r3 pilot and the r4 held-out run, checks whether
the failing assertion's literal was in L0 only, maps it to the L0 field and compares with
H3's questions and answers; it writes `results/analysis-bigcodebench/bigcodebench_gap.{json,md}`. `figures`
(`make figures`) draws the paper's figures into `paper/figures/` from the r3 and R2b
`bootstrap.json` files, recomputing per-condition intervals from `results.jsonl` with the
bootstrap module's own seeded resampling. `heldout_confirmatory` applies the preregistered
decision rules to the held-out run (Holm over the four primary contrasts). Following
section 5 of the preregistration, it scores a unit that hit the turn or context cap as a
failure even when its final workspace passes; it writes that primary analysis to
`confirmatory.{json,md}` and the final-workspace scoring, as a sensitivity analysis, to
`confirmatory_final_workspace.{json,md}` (issue #63).
`model_swap` (exploratory) compares a swapped-model pilot run (r5, Qwen3-14B) with the r3
pilot on the same tasks. It reports per-condition pass@1, the per-condition model difference
and the change in B1−H0, H2−H0, H3−H0 and H3−DISCARD, each with the paired task-level
bootstrap. It refuses the comparison unless the seed, the samples, the levels, the smoothing,
the detector and the generator settings other than the model and endpoint address recorded
in both run manifests are equal. It restricts both runs to the sample indices r5 completed
for every condition and task (a capped run of one or two sample-index shards) and refuses
uneven coverage. It writes `results/analysis-r5/model_swap.{json,md}`.

### `scripts/` and `colab/`: final-report studies

`run_vertex_full.py` (nine conditions on Gemini via Vertex AI) and `run_value_study.py` (SC and
P1) produce `results/runs/{r3-vertex-3p8flash,r3-vertex-3p7flash,r4-sc-37flash,r4-p1-37flash}/`.
`arch_study_frozen.py`, `arch_study_lora.py` and `arch_finalize.py` write
`results/analysis/arch-study/` (detector architectures on the 500 R2b train tasks);
`value_analysis.py` and `p1_analysis.py` write `results/analysis/value-study/`; `critic_h5.py`
writes `results/analysis/critic-h5/`. `check_report.py` recomputes every table, figure and
headline number of `paper/main.pdf` from `results/` and checks the 8-page body
(`PYTHONPATH=src uv run --with pypdf python scripts/check_report.py`); `paper/PROVENANCE.md`
maps numbers to sources. `colab/` holds notebooks that verify the digits and retrain the
trained components (see `colab/README.md`).

## Design principles

- **Determinism and provenance.** Every artifact records its inputs' hashes; splits and
  sampling are seeded. The test suite checks that committed artifacts agree with their
  manifests and recomputes the report and bootstrap numbers from the committed pilot units.
  It does not retrain the detector or rebuild the levels, so changes to that code must be
  checked by rerunning `make detector-smoothed` or `make levels`.
- **No leakage.** The 300 held-out tasks are never used for training, calibration, threshold
  selection or the pilot; hidden tests never enter the agent workspace.
- **CPU-first.** Everything except the Qwen pilots (vLLM on an A100) and the Gemini API runs
  runs on CPU, and the
  harness path is exercised end to end against a fake endpoint in tests.
- **Lazy heavy imports.** `torch` and `sentence-transformers` are imported only inside the
  detector functions that need them, so the rest of the package imports quickly.

## Technology stack

Python 3.12 managed by [uv](https://docs.astral.sh/uv/) with a committed `uv.lock`;
NumPy/SciPy/scikit-learn for the detector and statistics; PyTorch and sentence-transformers
for the frozen encoder; the `openai` client for vLLM; pytest for tests; ruff and mypy for
static checks; LaTeX (NeurIPS 2019 style) for the papers.
