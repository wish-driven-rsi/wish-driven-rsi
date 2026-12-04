# Preregistration: final held-out evaluation (run `r4-heldout`)

Written on 2026-12-04, before any model has seen a held-out task. The repository owner
approved this plan on 2026-12-04. The run manifest records the SHA-256 of this file. The
file is frozen when it is merged: any later change is a deviation, and the paper reports it
as one. A deviation is recorded in the run's `COLAB_RUN.md` and in the paper, never by
editing this file.

## 1. Question

Does asking the stakeholder recover the performance a coding agent loses when it gets an
under-specified wish (smoothed L3) instead of the full specification (L0)? The r3
development pilot (100 tasks) confirmed only the gap itself: B1 − H0 = +12.0 pp [+4.7,
+19.3]. Its clarification contrasts had 95% intervals 11–15 pp wide. This run measures the
same contrasts on the 300 v2 held-out tasks.

## 2. Frozen inputs

| input | path | SHA-256 |
| --- | --- | --- |
| levels records | `results/levels-v2/tasks.jsonl` | `bdf4c367f530c05b49646cd80b69096db969b8af988b0309dae251d689c38efa` |
| levels manifest | `results/levels-v2/manifest.json` | `9021d91cce8abb7357cd1da1014870ae4719968b2d95e48ba2bc7fb925a17c12` |
| derived tests | `data/derived/levels-v2/` | checked against the manifest with `wishrec.materialize --check-only --protocol v2` |
| detector (frozen v2 refit, **not refit**) | `results/detector-smoothed-v2/model.json` | file `3982a38c3f3280d776b8450e58425ea17a1682a1361e962d52ac05c74b09a3ab`; identity `fed78a9363bbd21515f61b7c51614000da0f8c006026a802a932fc37515443a5` |
| confirmatory analysis | `src/wishrec/analysis/heldout_confirmatory.py` | covered by the harness source hash and commit below |

These values are recorded at run time, in `results/runs/r4-heldout/manifest.json`: the git
commit, `config.harness_source_hash` (harness and detector sources), the SHA-256 of this
file, and the SHA-256 of the held-out smoothing artifact. The `final` runner command refuses
to start unless this file names the run id `r4-heldout`, the levels SHA-256 and the detector
file SHA-256 above.

**Held-out wishes are smoothed on the GPU, and the detector stays frozen.** The committed
r3 smoothing (`results/runs/r3-pilot/smoothing/`, 600 records) covers only the train and
pilot splits. The 300 held-out L3 wishes are smoothed once, before the harness run, into
`results/runs/r4-heldout/smoothing/`. They use the r3 procedure unchanged: the
`SMOOTH_SYSTEM` prompt, `Qwen/Qwen3-8B-AWQ` at temperature 0 and top_p 1 with thinking off,
and the raw-wish fallback. If more than 30 of the 300 wishes fall back (r3: 14/600), the
operator stops and reports before any harness unit runs. Smoothing changes only the wish
text. The detector reads the smoothed wishes but is not refit or recalibrated, and its
threshold does not change.

## 3. Design

- **Tasks:** all 300 tasks of the v2 `heldout` split (154 BigCodeBench, 43 HumanEval+, 103
  MBPP+). No task is excluded after a model output has been seen.
- **Conditions (confirmed plan):** B1 (L0, no dialogue), H0 (plain ReAct loop on the
  wish), H2 (generic clarification), H3 (detector-targeted clarification) and DISCARD (H3⁻:
  H3's questions are asked, but the answers are withheld). That is 300 × 5 × 3 = 4,500
  units.
- **Not run:** H1, H4, B2 and B3. Running all nine conditions would add 3,600 units (about
  4.8 more A100-hours) and exploratory estimates for test-first prompting (H1), sibling
  context (H4), resampling (B2) and the frontier substitute (B3). None of these is a primary
  question. Adding them would be a deviation.
- **Samples and seeds:** 3 samples per (condition, task). The generator seed is
  `20261204`, a second seed different from the pilot's `20261121`, and sample `s` uses
  `20261204 + s`.
- **Generation (as in r3):** `Qwen/Qwen3-8B-AWQ` on vLLM 0.34.0 (`--max-model-len 16384
  --gpu-memory-utilization 0.90`, no native tool flags) with the JSON text transport. Sampling
  is temperature 0.7, top_p 0.95 with thinking off. The loop has 12 turns and a question
  budget of 5; H3 asks 2–3 detector questions up front.
- **Command:** `python -m wishrec.harness.runner final --confirm-heldout --run-id r4-heldout
  --levels results/levels-v2 --preregistration docs/preregistration-heldout.md --detector
  results/detector-smoothed-v2/model.json --detector-sha256 <file SHA-256 above> --smoothed
  results/runs/r4-heldout/smoothing/wishes.jsonl`. It defaults to the five conditions, 3
  samples and seed 20261204. The run is sharded with `--shards/--shard` (sharding does not
  change the config) and driven by `notebooks/colab_a100_r4_heldout.ipynb`, the r3
  notebook adapted to this plan.

## 4. Metric and analysis

- **Metric:** pass@1 on the hidden tests. Each task's three sample indicators are averaged
  into a task-level mean, and each condition's score is the mean over the 300 tasks.
- **Contrasts:** for `a − b`, the mean of the task-level differences. The paired percentile
  bootstrap resamples tasks with **2000** resamples and seed **20261121**, and one shared
  index matrix serves every contrast, as in the pilot (`wishrec.harness.bootstrap`).
- **Primary family (Holm, family-wise α = 0.05, two-sided):**

  | # | contrast | hypothesis |
  | --- | --- | --- |
  | P1 | `B1-H0` | the full specification beats the wish loop (the gap exists) |
  | P2 | `H3-H0` | targeted clarification recovers part of the gap |
  | P3 | `H2-H0` | generic clarification recovers part of the gap |
  | P4 | `H3-DISCARD` | the answers, not the act of asking, carry the gain |

  The bootstrap p-value is `2 · min(P*(mean ≤ 0), P*(mean ≥ 0))` over the resamples. Holm's
  step-down procedure tests the k-th smallest p-value at α/(5 − k). The script is
  `python -m wishrec.analysis.heldout_confirmatory results/runs/r4-heldout/results.jsonl`,
  committed with this file.
- **Decision rules:**
  - A primary contrast is **confirmed** when its Holm-adjusted p ≤ 0.05 and its difference is
    positive. It is **reversed** when it is significant with a negative difference (reported
    as a harm), and **not confirmed** otherwise.
  - "Clarification recovers performance" is claimed only when P2 or P3 is confirmed.
    "Answers matter" is claimed only when P4 is confirmed.
  - The recovery fraction `(pass@1(c) − pass@1(H0)) / (pass@1(B1) − pass@1(H0))` for H2, H3
    and DISCARD is secondary and descriptive. It is interpreted only when P1 is confirmed.
  - A result that is not confirmed is reported with its 95% interval as a bound ("effects
    larger than the upper limit are unlikely"), never as evidence of no effect.
- **Secondary (descriptive, no multiplicity claim):** the `H3-H2` contrast, per-source and
  per-omitted-category pass@1, questions and turns per unit, cap hits, termination causes,
  tokens and GPU-hours.

## 5. Units, failures and exclusions

- A unit that hits the turn cap (`turn_cap_hit`) or the context cap (`context_cap_hit`) is a
  **failure** (pass = 0). The same holds for a unit that ends without a solution or that
  raises on the hidden tests.
- A unit with an endpoint error (`api_error`) is **missing, not failed**. It is retried on
  resume and never dropped silently. The confirmatory analysis runs only on the complete
  4,500 units. If a unit still errors after three further resume sessions, it is scored as
  a failure and listed by key. A sensitivity analysis then drops that task from every
  condition and is reported beside the primary result.
- Task exclusions are allowed only before the first harness unit, and only when the
  pre-run derived-test check (`materialize --check-only`) shows the task's files missing or
  mismatched. Each exclusion is listed. No task, unit or sample is excluded after outputs
  have been seen.
- The run is not restarted or resampled to change a result. `final` refuses `--force` on an
  existing run directory and refuses a different config there.

## 6. Expected precision (planned from r3, `results/analysis-r3/heldout_power.md`)

The plan draws 300 tasks with replacement from the 100 pilot tasks' paired differences, an
assumption that the held-out difference distribution matches the pilot's. Each draw uses the
same bootstrap, with 400 simulated evaluations.

| contrast | expected 95% CI half-width at n = 300 | MDE at 80% power (α = 0.05) | MDE, Holm worst case (α/4) |
| --- | --- | --- | --- |
| B1-H0 | 4.2 pp | 5.8 pp | 6.8 pp |
| H3-H0 | 3.9 pp | 5.5 pp | 6.6 pp |
| H2-H0 | 3.4 pp | 4.8 pp | 5.8 pp |
| H3-DISCARD | 3.9 pp | 5.6 pp | 6.7 pp |

The pilot gap was +12.0 pp, so P1 is well powered. A recovery of half the gap (about 6 pp)
sits at the edge of detectability for P2–P4, and smaller recoveries will likely not be
confirmed. The final report states this.

## 7. Held-out provenance (disclosed with the results)

The v2 held-out set is held out from every v2 fit: the detector, its calibration, its
thresholds and the r3 pilot. It is not fresh to the project. Of its 300 tasks, 58 were v1
held-out, 112 were v1 detector-train, 52 were v1 evolution (never used) and 78 were not in
the v1 build. None was a pilot task. The v1 detector-train overlap means a v1-era model fit
saw 112 of these wishes, but the frozen v2 detector did not.

**Pre-run contact with held-out tasks.** Before the run, held-out tasks are used only in
these ways:

- the integrity checks of the levels and derived tests;
- the split counts in `results/levels-v2/stats.json`;
- one CPU plumbing dry run (`scripts/local_fake_dry_run.py --heldout`) on 5 held-out tasks.
  Its in-process fake endpoint writes a constant stub (`return None`), so every pass rate
  is 0 by construction. No model sees a held-out wish, and no number from that dry run
  informs any choice here.

## 8. Reported regardless of outcome

- every condition's pass@1 and pass rate, the four primary contrasts with their 95% and
  Holm-level intervals, raw and Holm-adjusted p-values and decisions, and the recovery
  fractions;
- the units completed, retried and still missing, the cap hits per condition, the
  smoothing fallbacks, the GPU-hours and the $ cost;
- the provenance disclosure above, a pilot-vs-held-out comparison (descriptive only), and
  every deviation from this document.
