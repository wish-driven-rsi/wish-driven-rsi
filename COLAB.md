# Colab A100 runbook: the measured R2b pilot

This runbook covers the GPU pilot for *What Does a Wish Leave Out?*: corrected task levels
(whole-prose intent, inputs-only HumanEval+/MBPP+ visible tests), L3 smoothing with
Qwen3-8B, a detector refit on the smoothed wishes, a 5-task dry run, and the 100-task ×
3-sample × 9-condition pilot on one Colab A100-40GB runtime. The notebook is
[`notebooks/colab_a100_vllm.ipynb`](notebooks/colab_a100_vllm.ipynb).

**Scope.** This is the measured pilot, not the final study: do not run the 300 held-out tasks
here. No paid API is used; the only endpoint is the local vLLM server (or a tunnel to it).

**Status: complete.** The run finished on 2026-11-23 with 2,700/2,700 units, no held-out
task, 2.902 GPU-hours on one A100-SXM4-40GB and $0 paid API. The artifacts are committed
under `results/runs/r2b-pilot/`, the detector refit under `results/detector-smoothed/`, and
the papers report those numbers.

**Next run: r3 on the v2 data.** The re-run on `results/levels-v2/` uses its own notebook,
[`notebooks/colab_a100_r3.ipynb`](notebooks/colab_a100_r3.ipynb). Its operator steps are in
[r3 (v2) run](#r3-v2-run) at the end of this file. Sections 1–9 below describe the v1 R2b run.

## What is verified locally vs by the operator

Local CPU-only checks cover the levels and materialization, the notebook JSON and code cells,
the smoothing overlay, the endpoint probe, the sharded resumable runner, the aggregate report
and the 45-unit fake-endpoint pipeline. They do not cover vLLM serving on an A100, the real
Qwen3-8B-AWQ download, native tool-call availability, GPU memory/context limits, Colab
session limits or the Drive snapshot. The operator verifies those and records the results in
the checklist at the end.

## 1. Before you start

| Item | Requirement |
| --- | --- |
| Runtime | Colab **A100-40GB** (the measured run used one A100-SXM4-40GB). |
| Time | One A100 session can run the two config-stable shards; the measured shards took 1.385 h and 1.517 h (2.902 GPU-hours total). |
| Disk | About 60 GB free: project environment, a separate vLLM environment, Qwen3-8B-AWQ (~6 GB), Qwen3-Embedding (~1.2 GB), datasets and traces. |
| GitHub | A repo-scoped token with contents read/write, stored as the Colab secret `GITHUB_TOKEN` (notebook access enabled). It is used for the clone and the optional results branch, and is never printed. |
| Hugging Face | Public models; an optional `HF_TOKEN` secret helps with rate limits. |
| Persistence | Optional Google Drive mount. `PERSIST_TO_DRIVE = True` snapshots results after each shard and restores them after a reconnect. The measured run used `PERSIST_DIR = .../superagent-r2b-clean`. |
| Network | Local vLLM only; no paid API key. |

The project is not installed into `.venv` (`[tool.uv] package = false`). Cell 0 sets
`PYTHONPATH=/content/superagent/src`; every `python -m wishrec…` command needs it. On a local
shell, prefix `PYTHONPATH=src`.

The Colab kernel exports `MPLBACKEND=module://matplotlib_inline.backend_inline`, which the
project venv does not provide; the notebook forces `MPLBACKEND=Agg` for project subprocesses,
and the harness already scrubs the evaluation environment to `MPLBACKEND=Agg`.

**Clean start.** Use a new Colab runtime (Runtime → Disconnect and delete runtime) so
`/content` is empty, then upload the notebook. With no Drive snapshot, step 3 materializes the
derived tests from the committed corrected levels and downloads the pinned raw data, so no
stale `data/derived` is reused.

## 2. Run order and expected wall-clock

Run the notebook top to bottom. The timings below are the measured run's wall-clock shape;
record the actual values in `gpu_time.json`.

| Step | What it does | Where | Measured / expected |
| --- | --- | --- | --- |
| 0 | Runtime/GPU check | Colab | <1 min |
| 1 | Token, clone at `main`, record commit | Colab | 1–2 min |
| 2 | Install `uv`, `uv sync --frozen`, then `requirements-validation.txt` into `.venv` | CPU | 5–10 min |
| 3 | Verify/materialize derived tests from the committed inputs-only levels | CPU | 2–5 min including the pinned download |
| 4 | Install vLLM in `/content/vllm-env`, start the server, download the model | GPU | 10–30 min |
| 5 | Probe `/v1/models`, native tool calls and the text fallback; write `endpoint.json` | GPU | <2 min |
| 6 | Smooth the 500 train + 100 pilot wishes | GPU | 5–20 min |
| 7 | Refit the detector on the smoothed wishes (frozen encoder, CPU) | CPU | 5–20 min |
| 8 | 5-task × 9-condition dry run with traces and cost/time | GPU | 10–40 min |
| 9 | Pilot: 2 shards × (100 tasks × 3 samples × 9 conditions) | GPU | 2.902 h total (1.385 + 1.517) |
| 10 | Aggregate report and verification | CPU | <1 min |
| 11 | Zip download and optional results branch/PR | CPU | 1–10 min |

The pilot has **2,700 units** (100 × 3 × 9); B2 expands each unit into 5 direct samples. A
unit is one `(condition, task, sample)` trace. The shard split is by unit index modulo the
shard count, so each shard mixes conditions and the config hash stays identical. The session
guard starts no new shard with less than 30 minutes left.

## 3. Step details

### 3.1 Runtime, secrets, clone

- Runtime → Change runtime type → **A100 GPU**. The notebook records the actual GPU name.
- Runtime → Secrets → add `GITHUB_TOKEN` (repo-scoped: contents read/write) and enable
  notebook access. Add `HF_TOKEN` if needed.
- The clone is `--depth 1 --branch main`; the exact commit is printed and included in every
  manifest and in `results/runs/r2b-pilot/COLAB_RUN.md`.

### 3.2 Corrected levels and derived tests

`results/levels/` is the committed corrected artifact, rebuilt by:

```bash
make levels
```

The default `inputs_only` mode is the corrected protocol: the intent is the whole prose block
before the examples, and HumanEval+/MBPP+ visible tests print observed outputs instead of
expected values. The notebook pins
`EXPECTED_LEVELS_SHA256 = e4cf7564b38e17c040b8a37837c4757a8b5d4045791a1621331c91a15cd36436`,
requires 1,100 kept tasks with no shortfall, and requires the manifest's
`parsing.visible_tests` to be `inputs_only`. The corrected pool is 1,100 kept tasks from 1,549
valid candidates (1,651 parsed of 1,682 rows; kept by source: BigCodeBench 591, HumanEval+
132, MBPP+ 377), split 500/200/300 + 100 (train 60/171/269, evolution 24/69/107, held-out
36/103/161, pilot 12/34/54).

The pilot does **not** re-run `make levels`: it re-parses, re-validates and re-selects the
task set, so a different library environment can rebuild a different composition. Derived
tests are materialized from the committed records instead:

```bash
.venv/bin/python -m wishrec.materialize --tasks results/levels/tasks.jsonl \
  --visible-tests inputs_only --download --clean
```

This re-parses the pinned raw rows, writes the derived stub/visible/hidden/canonical files for
the committed tasks, and verifies each file's SHA-256 against the committed record. It does
not validate or re-select, so it cannot change the split. If raw data is missing it downloads
the pinned revisions first; the SHA-256s are checked.

After a Drive restore the notebook hashes **every** committed hidden and visible test. A
snapshot from a different task set can contain 1,100 hidden tests while missing the committed
keys; either case runs the materializer above and re-checks. The same cell runs the
`run_visible_tests` tool on one HumanEval+ and one MBPP+ task and requires
`Visible tests passed. Printed output:`, so the inputs-only mode is observed rather than
assumed.

If the levels SHA does not match (a rebuilt `results/levels/` rather than the committed
artifact), the notebook stops unless `ALLOW_LEVELS_DRIFT = True`; in that case commit the
run's `results/levels/` and `data_provenance.json` with the results, and never mix the
committed stats with a rebuilt split.

**BigCodeBench residual.** BigCodeBench's visible suite is a selection of `unittest` methods
with hard-coded expectations, so `inputs_only` cannot remove them without breaking the suite.
Its `examples` therefore remain visible; the corrected protocol is a full examples deletion
for HumanEval+/MBPP+ only.

### 3.3 vLLM server

The notebook installs vLLM into a separate environment and starts the server:

```bash
/content/vllm-env/bin/vllm serve Qwen/Qwen3-8B-AWQ \
  --max-model-len 16384 --gpu-memory-utilization 0.90 --port 8000
```

It waits until `http://127.0.0.1:8000/v1/models` responds, logging to `logs/vllm.log`.
`ENABLE_NATIVE_TOOL_CALLS = True` adds:

```bash
--enable-auto-tool-choice --tool-call-parser hermes
```

Without those flags, vLLM normally rejects or ignores OpenAI `tools`, so the harness uses the
JSON text protocol. Do not guess: the next step records the working transport.

### 3.4 Endpoint probe

`python -m wishrec.harness.endpoint_check` checks `/v1/models`, then makes one native tool
call and one text-protocol call with a trivial `echo` tool. It writes
`results/runs/r2b-pilot/endpoint.json` with:

- model ids from `/v1/models`;
- `native.ok` / `native.error` and `text.ok` / `text.error`;
- `selected_transport`: `native` or `text`;
- a sourceable `configs/vllm.env` with `VLLM_TOOL_MODE=<selected>`.

If neither transport works, the step fails; do not start the pilot. The probe never writes a
real key (`VLLM_API_KEY=EMPTY` for local vLLM).

### 3.5 L3 smoothing

The corrected L3 is the whole parsed prose intent block. Smooth the **500 detector-train** and
**100 pilot** wishes with Qwen3-8B at temperature 0:

```bash
PYTHONPATH=src .venv/bin/python -m wishrec.harness.smoothing \
  --run-id r2b-pilot --splits train pilot --workers 4
```

The artifact is `results/runs/r2b-pilot/smoothing/wishes.jsonl` (one record per task: raw
wish, smoothed wish, changed/fallback flags, model, timestamp, duration) plus a manifest with
the SHA-256. It is resumable: completed task keys are skipped. The 300 held-out tasks are
never sent to the endpoint.

Check the manifest: 600 records, `complete: true`, splits `{train: 500, pilot: 100}`, and a
fallback count you can explain. Fallbacks mean the model returned empty or unchanged text and
the raw wish was kept; a high fallback rate means the prompt/model is not behaving and should
be investigated before the detector refit.

### 3.6 Detector refit

The frozen `Qwen/Qwen3-Embedding-0.6B` encoder and the linear head are unchanged; only the
training text changes. The refit writes `results/detector-smoothed/` (model, metrics, manifest,
CV predictions, report) and leaves the earlier raw-label `results/detector/` artifact intact:

```bash
PYTHONPATH=src .venv/bin/python -m wishrec.detector.train \
  --run-id r2b --smoothed-wishes results/runs/r2b-pilot/smoothing/wishes.jsonl \
  --output results/detector-smoothed
```

Record whether the pre-smoothing detector was retrained (`RETRAIN_R1_DETECTOR`, default
False uses the committed artifact) in `results/runs/r2b-pilot/r1_detector.json`, with its
SHA-256. The pilot's H3/H3⁻ conditions always use the smoothed refit. Compare the refit's
macro-F1 / AUROCs to `results/detector/metrics.json`; if they collapse, stop and inspect the
smoothed wishes rather than running the pilot against a broken detector.

### 3.7 Five-task dry run

The cell refuses to continue if any unit fails with `ModuleNotFoundError` (the project venv is
missing `requirements-validation.txt`) or if **0/45** units pass. A 0/45 dry run is not a
model result; fix the environment/transport before starting the pilot.

Every condition runs on the first five pilot tasks with one sample (45 units), using the
smoothed wishes, the refit detector and the corrected inputs-only visible tests. The
BigCodeBench visible tests in those tasks remain assertion-based. The notebook prints each
unit's compact trace, token totals, `$0` paid cost, GPU name and wall time, and requires
exactly 45 units. A fresh dry run is enforced: restored dry-run units and `results/cache` are
cleared first, and the cell refuses a result completed in under 60 s or with zero tokens (that
is a cache/snapshot replay, not an endpoint test). Do not start the pilot if a condition fails
systematically, the transport changes mid-run, or a 400 context-length error appears.

### 3.8 The pilot

```bash
PYTHONPATH=src .venv/bin/python -m wishrec.harness.runner pilot \
  --run-id r2b-pilot --samples 3 --workers 2 --shards 2 --shard 0 \
  --smoothed results/runs/r2b-pilot/smoothing/wishes.jsonl \
  --detector results/detector-smoothed/model.json \
  --output results/runs/r2b-pilot
```

- `pilot` selects only the disjoint corrected 100-task development split; `--split heldout`
  is refused.
- Units are written atomically under `results/runs/r2b-pilot/units/<condition>/<sample>/`.
- Resume skips units already complete **and free of API errors**; a unit whose loop hit an
  API error is retried on the next invocation. The config hash covers tasks, conditions,
  samples, endpoint identity, smoothing artifact SHA-256 and detector SHA-256, so changing
  any of those without `--force` is refused instead of silently mixing runs.
- `--shards/--shard` only change which units this session executes; the manifest keeps the
  full plan and records each shard's finish. Each shard rewrites the aggregate `summary.json`
  and `report.md`.
- After each shard the notebook snapshots `results/runs`, `results/detector-smoothed`,
  `results/cache`, `data/` and `logs/` to Drive and appends a marker to
  `results/runs/r2b-pilot/shards.jsonl`.

Change `WORKERS` only after checking vLLM throughput and memory; 2 is the documented default.
Do not change `SAMPLES`, `SHARDS`, `RUN_ID` or the task selection between sessions, or the
config hash will reject the run.

### 3.9 Report

```bash
PYTHONPATH=src .venv/bin/python -m wishrec.harness.report results/runs/r2b-pilot --require-complete
```

The report writes `summary.json` and `report.md` with:

- pass@1 / pass rate per condition (B2's unit `pass` is any of its five samples; its
  `pass_at_1` is the first sample); recovery uses pass@1;
- **recovery** = `(pass@1(c) − pass@1(H0)) / (pass@1(B1) − pass@1(H0))`;
- **per-category recovery** grouped by the L0 category that a task's L3 omits
  (`signature_types`, `examples`, `constraints`, `error_behaviour`). The nine-condition pilot
  does not run separate L2_c single-field-drop conditions, so this grouping is the
  attribution available without extra GPU hours; the report says so.
- failure buckets by exception, token totals, `$0` paid cost, wall-clock/GPU-hour estimate,
  missing unit counts, and a held-out-usage check (must be 0).

`--require-complete` exits non-zero unless all 2,700 units exist and no held-out task was
used. The notebook reruns without that flag on a partial run so you can see progress.

## 4. Resume after a disconnect or session end

1. Reconnect with an **A100-40GB** runtime and rerun cells 0–7. The notebook mounts Drive,
   restores the latest snapshot (including `data/` and `results/runs/`), and restarts vLLM.
   Re-run the endpoint probe; it should select the same transport.
2. Rerun the shard cell. `shards.jsonl` skips completed shards; within a shard, completed
   units are skipped and API-error units are retried.
3. If Drive persistence is off, copy the whole `results/` tree and `data/` out of the dying
   session before it ends, then restore them into the fresh clone before rerunning.
4. After the last shard, run the report and bundle cells. Do **not** change the config
   between sessions; if you must (e.g. raising `--max-model-len`), record the change in the
   run notes and re-run affected units.

The measured run fit two shards into one session; if a rerun needs more time, keep the same
`SHARDS` and continue across sessions. Completed units are skipped.

## 5. Alternative: run vLLM in Colab, harness locally

If you prefer to keep the harness and detector on your laptop while the A100 only serves the
model:

1. Run cells 0–4 of the notebook to start vLLM, then expose the port with a tunnel:

   ```bash
   # cloudflared (no account needed for a quick tunnel)
   !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared
   !chmod +x /usr/local/bin/cloudflared
   !nohup cloudflared tunnel --url http://127.0.0.1:8000 > /content/cloudflared.log 2>&1 &
   ```

   Read the `https://….trycloudflare.com` URL from the log. `ngrok http 8000` works the same
   way if you already have ngrok. Treat the tunnel URL as a temporary credential: anyone with
   it can use the endpoint, so stop the tunnel when done and never commit it.

2. On the local machine (CPU-only steps):

   ```bash
   PYTHONPATH=src uv run python -m wishrec.materialize --tasks results/levels/tasks.jsonl \
     --visible-tests inputs_only --download --clean
   cp configs/vllm.env.example configs/vllm.env
   export VLLM_BASE_URL=https://<tunnel-host>/v1 VLLM_API_KEY=EMPTY VLLM_MODEL=Qwen/Qwen3-8B-AWQ
   PYTHONPATH=src uv run python -m wishrec.harness.endpoint_check --run-id r2b-pilot
   PYTHONPATH=src uv run python -m wishrec.harness.smoothing --run-id r2b-pilot --splits train pilot
   PYTHONPATH=src uv run python -m wishrec.detector.train --run-id r2b \
     --smoothed-wishes results/runs/r2b-pilot/smoothing/wishes.jsonl \
     --output results/detector-smoothed
   PYTHONPATH=src uv run python -m wishrec.harness.runner pilot --run-id r2b-pilot \
     --samples 3 --workers 2 --shards 2 --shard 0 \
     --smoothed results/runs/r2b-pilot/smoothing/wishes.jsonl \
     --detector results/detector-smoothed/model.json
   ```

   Keep the Colab tab alive for the whole run. The notebook's Drive persistence does not apply
   to local runs, so keep `results/runs/` and `data/` locally.

3. If the tunnel dies mid-run, restart it and update `VLLM_BASE_URL`; the generator identity
   in the config hash includes the base URL, so use `--force` only for units that failed
   against the dead endpoint, or accept that the rerun will refuse a config change. Prefer the
   in-Colab path for a clean manifest.

## 6. Troubleshooting

### No A100 / CUDA out of memory at model load

- The notebook requires an A100 and stops if `nvidia-smi` does not name one.
- Qwen3-8B-AWQ is an AWQ checkpoint; install vLLM with AWQ support (the default wheel has it).
  If loading fails, first confirm the model id and that the weight format is AWQ.
- `--gpu-memory-utilization 0.90` assumes the A100 is otherwise idle. On a shared GPU lower
  it to `0.85`; if 16k context still OOMs at load, try `--max-model-len 8192` for a smoke
  test, then restore 16384 for the pilot, or use `--enforce-eager` (slower, less memory
  overhead).
- Delete a stale vLLM process before restarting: `pkill -f "vllm serve"` and wait for the GPU
  memory to be released.

### Context-length errors during H4 or long loops

The H4 prompt includes five sibling implementations, and any loop can pile up corrective
feedback, so a conversation can grow past 16k tokens within 12 turns. vLLM then returns a 400
`maximum context length` error. The context window is a budget cap like the turn cap: the
loop ends, the unit records `context_cap_hit` (not `api_error`), its workspace is evaluated,
and it counts as a completed unit. A seeded retry would overflow identically, so there is
nothing to rerun; the reports count these units under "context caps". Do not silently shrink
the H4 sibling context: the condition is defined by that context.

Run directories made before this rule (the R3 pilot) recorded the overflow as `api_error`,
so those units are counted as missing and re-run on resume. Convert them in place, then
refresh the aggregate report:

```bash
PYTHONPATH=src .venv/bin/python -m wishrec.harness.reclassify results/runs/r3-pilot --dry-run
PYTHONPATH=src .venv/bin/python -m wishrec.harness.reclassify results/runs/r3-pilot
PYTHONPATH=src .venv/bin/python -m wishrec.harness.report results/runs/r3-pilot
```

The tool keeps each unit's evaluation and `config_hash`, records a `reclassified` provenance
block, rebuilds `results.jsonl` from the manifest's stored config, and is idempotent.

### Native tool calls are unavailable / 400 "auto tool choice is not enabled"

This is expected with the plain `vllm serve` command. The probe records native as failed and
selects `text`; the JSON text protocol is fully supported. To prefer native calls, restart
vLLM with `--enable-auto-tool-choice --tool-call-parser hermes` and re-run the probe. If both
probes fail, do not start the pilot: check the model id, the chat template and the vLLM log;
the probe's recorded errors are the evidence.

### Model download is slow or fails

Set `HF_HOME=/content/models` (the notebook already does), retry with `HF_TOKEN` if rate
limited, and check free disk. Qwen3-8B-AWQ is ~6 GB and Qwen3-Embedding-0.6B ~1.2 GB. A
partially downloaded cache can be resumed; a corrupted blob should be removed and fetched
again. The vLLM wait loop allows 35 minutes.

### `make levels` fails or reports a shortfall

- Use the corrected protocol, which is the default: `make levels`. Plain
  `make levels VISIBLE_TESTS=full` writes full-mode visible tests and will not match the
  committed records.
- Install/retry the pinned validation libraries (`requirements-validation.txt`); some
  BigCodeBench tasks need them for canonical validation.
- Network flakiness: rerun `make levels`; downloads are cached under `data/raw/` and validation
  results under `data/cache/validation/`.
- The narrow intent verb allow-list rejects HumanEval+ rows with no allow-listed requirement
  verb and rows under five tokens (27 rows, plus the `ref_func` exclusions). That is expected
  and recorded. If `counts.shortfall > 0`, identify the cause and apply the smallest
  documented fix (for example broadening the verb list to common imperatives while keeping
  the verb rule), rebuild, and report both counts; do not shrink the split or pad tasks.
- A shortfall is data, not a bug: record the exact shortfall from
  `results/levels/manifest.json` and stop; do not pad or substitute tasks.

### The detector refit looks wrong

Compare `results/detector-smoothed/metrics.json` with the earlier
`results/detector/metrics.json`. A large macro-F1/AUROC drop usually means the smoothed wishes
are degenerate (empty, truncated, or all identical). Inspect a sample of
`smoothing/wishes.jsonl`, check the fallback count and the model id, and rerun the smoothing
with `--force` if needed. Do not change labels or the held-out boundary.

### Colab disconnects

Rerun from cell 0; restore is automatic when Drive is mounted. Completed units are skipped,
API-error units are retried, and completed shard markers prevent redundant shard runs. See
section 4.

### Results branch / token problems

The token is only passed through the git credential helper environment. If the push fails,
check that the token has **contents write** on `wish-driven-rsi/wish-driven-rsi`; a read-only token can
still clone but not push. The notebook refuses to package any file containing the token. Never
paste a token into a cell, issue comment or the results directory.

### B3 endpoint

With no `VLLM_FRONTIER_*` variables, B3 reuses the same Qwen3-8B endpoint at temperature 0.7,
which is the documented `$0` behaviour. The run manifest records the frontier identity; do not
add a paid endpoint for this pilot.

## 7. Operator checklist

The measured run satisfies these; record each answer when rerunning.

- [ ] A100 GPU name and vLLM version recorded in `environment.json`; `/v1/models` returned
      `Qwen/Qwen3-8B-AWQ`.
- [ ] `endpoint.json` records native and text probe results and the selected transport; the
      pilot used that transport throughout.
- [ ] `results/levels/manifest.json` says `parsing.visible_tests = inputs_only`, 1,100 kept
      tasks and no shortfall; the notebook's levels SHA check passed.
- [ ] Derived materialization used `--visible-tests inputs_only`; the notebook's hidden+visible
      hash check reached 1,100/1,100 and `run_visible_tests` returned printed output for a
      HumanEval+ and an MBPP+ task.
- [ ] The 500/200/300 + 100 split is reported.
- [ ] Smoothing manifest: 600 records, `complete: true`, splits `{train: 500, pilot: 100}`,
      fallback count explained; artifact SHA-256 recorded.
- [ ] Detector refit on smoothed wishes completed; `results/detector-smoothed/metrics.json`
      and `report.md` exist; retrain choice and SHA-256 recorded in `r1_detector.json`.
- [ ] 5-task dry run: 45/45 units, traces/cost/GPU time printed, no systematic condition
      failure.
- [ ] Pilot: 2,700/2,700 units complete (or the exact missing units listed); B2 expands to
      five direct samples; held-out used = 0.
- [ ] `summary.json`/`report.md` contains pass@1, recovery, per-category recovery, failure
      buckets; GPU-hours are recorded (the measured run used 2.902 h); paid cost = $0.
- [ ] `r2b-artifacts.zip` downloaded and/or a results branch/PR opened; it contains no token.
- [ ] BigCodeBench's assertion-based visible tests (examples still visible) are recorded as a
      limitation; the report does not claim a full examples deletion.
- [ ] The 300 held-out tasks were not run by this runbook.

## 8. Artifact inventory

| Path | Contents |
| --- | --- |
| `results/runs/r2b-pilot/smoothing/wishes.jsonl` | 600 smoothed wishes + provenance |
| `results/runs/r2b-pilot/smoothing/manifest.json` | endpoint, splits, counts, artifact SHA-256 |
| `results/detector-smoothed/` | smoothed refit model, metrics, CV predictions, report |
| `results/runs/r2b-pilot/endpoint.json` | `/v1/models`, native/text probes, selected transport |
| `results/runs/r2b-pilot/r1_detector.json` | committed vs retrained pre-smoothing detector |
| `results/runs/r2b-pilot/units/` | one trace per (condition, task, sample) |
| `results/runs/r2b-pilot/results.jsonl` | compact per-unit results |
| `results/runs/r2b-pilot/summary.json`, `report.md` | aggregate metrics |
| `results/runs/r2b-pilot/gpu_time.json` | shard wall-clock and GPU-hour estimate |
| `results/runs/r2b-pilot/environment.json` | GPU, vLLM, model, transport, hashes, commit |
| `results/runs/r2b-pilot/data_provenance.json` | run id, levels SHA-256/parse mode, commit, transport |
| `results/levels/` | corrected levels (`tasks.jsonl`, `manifest.json`, `stats.json`) |
| `results/runs/r2b-pilot/dry-run/` | 5-task dry run traces, summary, dry_run.json |
| `r2b-artifacts.zip` | downloadable bundle of the above (full traces included) |

## 9. Known limitations

- The nine-condition pilot does not run the L2_c single-field-drop conditions; per-category
  recovery is grouped by omitted L0 category and labelled as such in the report.
- The 100-task pilot is a development set; the 300 held-out tasks remain future work, and
  every headline number must still average the seeds the milestone states.
- vLLM version, CUDA/torch stack and Colab hardware can drift; record them in the run
  manifest and the results branch. The repo pins datasets and the project environment, not the
  A100 runtime.
- `--max-model-len 16384` is the measured setting. If H4 context errors force 32768, record
  that operational change; it does not enter the run config hash.
- **BigCodeBench visible tests are assertion-based.** `VISIBLE_TESTS=inputs_only` prints
  observed results for HumanEval+ and MBPP+ only. BigCodeBench's visible `unittest` methods
  still carry hard-coded expected values, so its `examples` stay visible; the corrected
  protocol is not a full examples deletion.
- **Task composition changes.** The corrected pool keeps all valid HumanEval+/MBPP+ tasks and
  fills to 1,100 with BigCodeBench, so per-source composition differs from the earlier pilot.
- No paid API and no held-out leakage are enforced by the code and checked by the report; the
  operator still verifies the token/secret handling and the final artifact bundle.

## r3 (v2) run

r3 repeats the R2b pilot with the same setup on the corrected v2 data. The notebook is
[`notebooks/colab_a100_r3.ipynb`](notebooks/colab_a100_r3.ipynb), and the run id is
`r3-pilot` (issue #34). Nothing in the v1 notebook or the v1 artifacts changes.

**Status: ready, not yet run.** The CPU path was checked locally against a fake endpoint; see
[`results/runs/r3-local-dry-run/README.md`](results/runs/r3-local-dry-run/README.md).

| | R2b (v1) | r3 (v2) |
| --- | --- | --- |
| Levels | `results/levels/` | `results/levels-v2/` (parser protocol v2, split v2), derived tests in `data/derived/levels-v2/` |
| Pilot tasks | 100 | the same 100 keys (pinned), with v2 records |
| Model / vLLM | `Qwen/Qwen3-8B-AWQ`, vLLM 0.34.0 | the same; the notebook pins `vllm==0.34.0` |
| Serving flags | `--max-model-len 16384 --gpu-memory-utilization 0.90`, no tool flags | the same |
| Transport | `text` | must be `text` (checked) |
| Sampling | temperature 0.7, top_p 0.95, thinking off; smoothing at temperature 0 | the same (checked against the R2b manifest) |
| Units | 100 × 3 samples × 9 conditions = 2,700 | the same |
| Harness | as of 2026-11-23 | adds loop feedback, the stub-finish guard, B2 seeds and configured sampling |
| Detector refit | `results/detector-smoothed/` (run id r2) | `results/detector-smoothed-v2/` (run id `r3`) |
| Pre-pilot gate | 5-task dry run | `--limit 3` smoke run (3 tasks × 9 conditions) |

### Operator setup

1. **Runtime.** Use Runtime → Change runtime type → **A100 GPU**. Start from a fresh runtime
   (Runtime → Disconnect and delete runtime) so `/content` is empty. The notebook warns loudly
   when the GPU is not an A100, and it records the GPU name in every manifest.
2. **GitHub token.** Create a fine-grained personal access token with these settings:
   - resource owner `wish-driven-rsi`;
   - repository access "Only select repositories" → `wish-driven-rsi/wish-driven-rsi`;
   - repository permissions → **Contents: Read and write** (Metadata: read is added
     automatically).

   If the organisation requires approval for fine-grained tokens, an owner must approve it
   first. The token clones the repository and pushes the `results/r3-pilot` branch. It never
   needs access to `main`, and branch protection blocks pushes there anyway.
3. **Colab secrets.** Open Runtime → Secrets (the key icon) and add `GITHUB_TOKEN` with
   **Notebook access** switched on. `HF_TOKEN` is optional; the models are public, so it only
   helps with rate limits. The notebook reads both through `google.colab.userdata` and never
   prints them.
4. **Drive.** Leave `PERSIST_TO_DRIVE = True` and allow the Drive mount when Colab asks. After
   each long step, the notebook writes `MyDrive/wish-driven-r3/r3-results.zip`. With the traces
   it stays under about 150 MB. A reconnect restores it.
5. **Disk.** About 60 GB free, as for R2b.

### Expected time and compute-unit budget

| Step | Expected |
| --- | --- |
| 0–2: GPU check, clone, `uv sync`, validation libraries | 5–10 min |
| 3: v2 data check (materializes the derived tests on a fresh runtime) | 2–5 min |
| 4: vLLM install, server start, model download | 15–30 min |
| 5: endpoint check and sampling parity | < 2 min |
| 6: `--limit 3` smoke run (27 units) | 5–10 min |
| 7: smoothing, 600 wishes | 5–20 min |
| 8: detector refit (CPU on the GPU runtime) | 5–20 min |
| 9: pilot, 2 shards | about 3 h (R2b: 1.385 h + 1.517 h) |
| 10–11: report, bootstrap, analysis, push | 5–15 min |

The total is **about 4–5 A100-hours** of connected runtime, and the cost is $0 in paid
APIs. Colab bills an A100 runtime in compute units for every connected hour, idle time
included. The rate is roughly 12–15 compute units per hour, which makes this run about
**50–75 compute units**. Check the current rate under Resources in Colab before you start.
Colab Pro includes 100 units a month. Disconnect and delete the runtime as soon as the push
cell finishes. `gpu_time.json` records each timed step and estimates the compute units from
`COMPUTE_UNITS_PER_GPU_HOUR`; update that parameter to the rate Colab shows.

### Cell order

Run the cells top to bottom (Runtime → Run all works). Each section stops with an error
rather than continuing on bad state.

0. Parameters and GPU check.
1. Secrets, clone `main`, record the commit.
2. `uv sync --frozen` and `requirements-validation.txt`.
3. Drive restore. Then the v2 data check: tasks SHA-256, protocol v2 / `inputs_only`, splits
   500/200/300/100, pilot keys equal the v1 pilot keys, `wishrec.materialize --check-only
   --protocol v2` (it materializes on failure), and `run_visible_tests` on HumanEval+ and MBPP+.
4. Install vLLM (`vllm==0.34.0`) and start `vllm serve Qwen/Qwen3-8B-AWQ` with R2b's flags.
5. Endpoint check. The transport must be `text`, and the generator and B3 identities must
   equal R2b's.
6. **`--limit 3` smoke run.** This step smooths 3 pilot wishes and runs 3 tasks × 9
   conditions with the committed v1 refit standing in for H3/H3⁻. It must pass: 27/27 units,
   no API errors, no `ModuleNotFoundError`, at least one pass, and real tokens. If it fails,
   stop and fix it; the pilot cell refuses to start without `results/runs/r3-smoke/smoke.json`
   saying `ok`.
7. Smoothing of the v2 train and pilot wishes (600 records). The step fails on more than 60
   fallbacks; R2b had 12.
8. Detector refit, run id `r3`, into `results/detector-smoothed-v2/`. The step fails if
   macro-F1 drops below 0.5; the R2b refit scored 0.792.
9. Pilot: 2 shards × (100 tasks × 3 samples × 9 conditions), then `gpu_time.json`,
   `environment.json` and `data_provenance.json`.
10. Report (`--require-complete`), paired bootstrap, and the `make analysis` equivalent into
    `results/analysis-r3/`.
11. Zip download, then a push to the `results/r3-pilot` branch and a printed compare link.

### On a disconnect

1. Reconnect to an **A100** runtime and run all the cells again. Drive restores the latest
   snapshot, including the smoothing, the refit, the completed shards and their units. vLLM
   restarts, and the endpoint check runs again.
2. The smoke run repeats (5–10 min). That re-checks the new session before more GPU time is
   spent.
3. Completed steps resume cheaply: smoothing skips completed keys, the refit is
   deterministic, completed shards are skipped through `shards.jsonl`, and completed units
   are skipped inside a shard. A shard is marked done only when none of its units has an
   API error. A shard with errors is retried once at once, and again every time the pilot
   cell runs, until it is clean. Only its failed units are re-executed. If a shard keeps
   failing, read the `errors` list in `results/runs/r3-pilot/manifest.json`; a recurring
   context-length error is covered in section 6.
4. Do not change `RUN_ID`, `SAMPLES`, `SHARDS`, the conditions or the serving parameters
   between sessions. The run config hash covers them, and the runner refuses to mix configs.
5. If Drive persistence is off, download `results/` and `data/` before the session ends,
   and restore them into the new clone.

### If the pinned vLLM version does not install or does not serve

Colab's CUDA image changes over time, so `vllm==0.34.0` may stop working. There are two
cases:

- **The install fails.** Set `ALLOW_VLLM_FALLBACK = True` in section 0 and run the cells
  again from the top. Section 4 then installs `vllm>=0.8.5`.
- **The install succeeds, but the server exits or never comes up** (the cell says so, and
  `logs/vllm.log` shows a CUDA or driver error). Set `USE_VLLM_FALLBACK_NOW = True` and run
  the cells again from the top. Section 4 stops any server, deletes `/content/vllm-env` once
  and installs `vllm>=0.8.5` there.

Either way, the version that actually ran is recorded in `environment.json`
(`vllm_version_matches_r2b: false`). Report this drift in the PR; it is a deviation from
R2b's setup. The other troubleshooting in section 6 (OOM, context length, model download)
applies unchanged.

### Handing the results back

1. The last cell pushes the branch `results/r3-pilot` (or `results/r3-pilot-<timestamp>` if
   that branch already exists) and prints
   `https://github.com/wish-driven-rsi/wish-driven-rsi/compare/main...results/r3-pilot?expand=1`.
   Open the PR from that link with "Part of #34." in the body.
2. Download the executed notebook (File → Download → .ipynb) and attach it to the PR, or
   commit it as `results/runs/r3-pilot/colab_a100_r3.ipynb`, as R2b did.
3. In the PR, report:
   - the GPU and the vLLM version;
   - the transport and the smoke result;
   - the smoothing fallbacks and the r3 refit macro-F1;
   - units (2,700/2,700) and held-out used (0);
   - GPU-hours and compute units from `gpu_time.json`;
   - anything you changed.
4. If the push fails (for example, a token without Contents write), the downloaded
   `r3-artifacts.zip` holds the same files. Upload it to the issue or a Drive link instead.
   Never paste the token anywhere.
5. v1 and v2 held-out numbers are not comparable: only 58 of the 300 v2 held-out tasks were
   v1 held-out. r3 runs only the 100-task development pilot.

### How the committed r3 run was executed (Colab CLI)

The committed `results/runs/r3-pilot/` was not run from the browser. It was driven from a
local terminal with the Colab CLI (`google-colab-cli` 0.8.0, `colab --auth=adc`) on
2026-12-02/03. The cell code is the notebook's own; only these overrides differ:

- `PERSIST_TO_DRIVE = False` and `PUSH_RESULTS = False`. No Drive mount, and no GitHub token
  on the VM: the public repository is cloned anonymously, and the results were fetched with
  `colab download` and committed from the local machine (#49).
- Secrets come from the kernel environment instead of `getpass`, since there is no
  interactive prompt. The last cell skips `files.download` and the token scan when no
  token is set.
- `colab exec` resets the working directory between calls, so each cell after the clone
  starts with `os.chdir(REPO_DIR)`.
- `colab exec` sometimes hangs while connecting and gives up after a silent period. Long
  cells therefore ran in a background thread inside the kernel, each printing to its own
  log under `/content`, and were polled with short, retried `colab exec` calls. Kernel
  state is shared, as in the notebook.

Sequence: `colab new -s r3 --gpu A100` (two "Service Unavailable" retries before an
A100-SXM4-40GB was assigned) → cells in order → `colab download` of
`/content/r3-artifacts.zip` → `colab stop -s r3`. Smoke passed 27/27, smoothing used 14
fallbacks, and the refit macro-F1 was 0.819.

The pilot stored 2,698 units. Two H0/H4 units on BigCodeBench/1097 overflowed the
16,384-token context on every seeded retry. They were relabelled as context caps with
`python -m wishrec.harness.reclassify results/runs/r3-pilot` (#50), giving 2,700/2,700.
The report, bootstrap and analyses (cell 11's CPU steps) were then run locally.

Total: 3.65 GPU-h in `gpu_time.json`, and 44.7 compute units by the Colab balance.

## Held-out evaluation (r4)

r4 is the final evaluation: the 300 v2 held-out tasks, run once under
[`docs/preregistration-heldout.md`](docs/preregistration-heldout.md) (issue #63). The owner
approved the primary set: **B1, H0, H2, H3 and H3⁻ × 3 samples × 300 tasks =
4,500 units**, with seed 20261204. The notebook is
[`notebooks/colab_a100_r4_heldout.ipynb`](notebooks/colab_a100_r4_heldout.ipynb). It is the
r3 notebook with these changes:

| | r3 (pilot) | r4 (held-out) |
| --- | --- | --- |
| Tasks | 100 pilot | 300 held-out (154 BigCodeBench, 43 HumanEval+, 103 MBPP+) |
| Conditions | all 9 | B1, H0, H2, H3, H3⁻ |
| Seed | 20261121 | 20261204 |
| Smoothing | 500 train + 100 pilot wishes | the 300 held-out wishes, same prompt and temperature 0, behind `--confirm-heldout --preregistration` |
| Detector | refit into `results/detector-smoothed-v2/` | **frozen**: that file, checked by SHA-256 (`3982a38c…`), with no refit |
| Smoke gate | 3 pilot tasks × 9 conditions | 3 pilot tasks × 5 conditions, committed r3 pilot smoothing, frozen detector |
| Run command | `runner pilot` | `runner final --confirm-heldout --preregistration … --detector … --detector-sha256 …` |
| Analysis | `bootstrap`, `make analysis` | `wishrec.analysis.heldout_confirmatory` (Holm over the primary family; capped units fail per preregistration §5, with the final-workspace scoring in `confirmatory_final_workspace.md` as sensitivity) and NoSolution causes |
| Results branch | `results/r3-pilot` | `results/r4-heldout` |

Operator setup, the vLLM fallback and the hand-back follow the r3 section above. Replace
`r3` with `r4` in the Drive path (`MyDrive/wish-driven-r4/r4-results.zip`), in the branch and
in the zip name. Open the PR with "Part of #63.".

### Guards

`runner final` refuses to start in any of these cases:

- `--confirm-heldout` is missing;
- the preregistration does not exist, or does not name the run id `r4-heldout`, the levels
  SHA-256 and the detector SHA-256;
- `--detector-sha256` does not match the detector file;
- the held-out wishes were smoothed under another preregistration.

The preregistration's SHA-256 enters the run config. Editing that file mid-run, changing the
conditions, samples or seed, or passing `--force` on the existing run directory is refused.
`SHARDS` can change between sessions. `smoke`, `pilot` and `run` still refuse
`--split heldout`.

### Expected time and compute units

The estimate comes from [`results/analysis-r3/heldout_power.md`](results/analysis-r3/heldout_power.md).
r3's unit wall times are averaged per (condition, source), calibrated to its measured
3.503 shard-hours for 2,700 units (4.67 s of A100 time per unit with two workers), and
scaled to the held-out source mix at 3 samples:

| condition | r3 s/unit (summed over 2 workers) | r3 tokens/unit | held-out shard-hours |
| --- | --- | --- | --- |
| B1 | 8.3 | 8,017 | 1.10 |
| H0 | 7.3 | 8,521 | 0.95 |
| H2 | 8.0 | 9,562 | 1.03 |
| H3 | 10.2 | 10,394 | 1.30 |
| H3⁻ | 8.7 | 9,220 | 1.12 |
| H1 | 9.0 | 11,690 | 1.16 |
| H4 | 9.1 | 18,443 | 1.17 |
| B2 | 15.8 | 2,708 | 2.06 |
| B3 | 3.5 | 268 | 0.46 |

| set | units | shard-hours | plus setup (install, serve, smoke, held-out smoothing) | compute units at 12–13/h |
| --- | --- | --- | --- | --- |
| **primary 5 (approved)** | 4,500 | 5.5 | **≈ 5.6–5.8 A100-hours** | **≈ 67–75** |
| all 9 (not planned) | 8,100 | 10.3 | ≈ 10.5–10.6 A100-hours | ≈ 126–138 |

r3 used 3.65 GPU-hours and 44.7 compute units (12.2 per hour). The primary run fits one
Colab session with `SESSION_BUDGET_H = 10`. `SHARDS = 3` gives about 1.9 hours per shard,
so a disconnect costs little. The nine-condition run would need more than Colab Pro's 100
monthly units and probably two sessions. The setup time repeats after a reconnect.

### CPU dry run of the held-out path

`scripts/local_fake_dry_run.py --heldout` runs the r4 path end to end on 5 held-out tasks
against an in-process fake endpoint. It covers the guarded smoothing, the frozen detector,
`run_final` with the real preregistration, the refusal of `--force`, the report and the
confirmatory analysis. The fake endpoint writes a constant stub, so every pass rate is 0. See
[`results/runs/r4-local-dry-run/README.md`](results/runs/r4-local-dry-run/README.md).

## Exploratory model swap (r5)

r5 (`r5-qwen14b`) asks whether the pilot's pattern holds with a larger generator. It is
**exploratory and not preregistered**. The notebook is
[`notebooks/colab_a100_r5_model_swap.ipynb`](notebooks/colab_a100_r5_model_swap.ipynb). It is
the r3 notebook with only the served model changed, restricted to the five primary
conditions, and with no smoothing or refit step.

**Status: run complete (2026-12-05).** 1,500/1,500 units, 0 unit errors, 2.09 GPU-hours and
21.5 Colab compute units (account balance 129.61 before, 108.11 after; `gpu_time.json`'s
timed-step estimate is 23.0) on an A100-SXM4-40GB; see
[`results/runs/r5-qwen14b/COLAB_RUN.md`](results/runs/r5-qwen14b/COLAB_RUN.md) and the comparison in
[`results/analysis-r5/model_swap.md`](results/analysis-r5/model_swap.md). Do not rerun it. The CPU
path was checked first against a fake endpoint; see
[`results/runs/r5-local-dry-run/README.md`](results/runs/r5-local-dry-run/README.md).

| | r3 (pilot) | r5 (model swap) |
| --- | --- | --- |
| Tasks | 100 pinned pilot tasks, v2 levels | the same |
| Conditions | all 9 | B1, H0, H2, H3, H3⁻ |
| Samples / seed | 3 / 20261121 | the same, so every unit is paired with its r3 unit |
| Units | 2,700 | 1,500 |
| Model | `Qwen/Qwen3-8B-AWQ` | **`Qwen/Qwen3-14B-AWQ`** |
| vLLM / flags / transport | 0.34.0, `--max-model-len 16384 --gpu-memory-utilization 0.90`, `text` | the same |
| Sampling | temperature 0.7, top_p 0.95, thinking off | the same |
| Smoothed L3 wishes | made in r3 by Qwen3-8B | **reused**: `results/runs/r3-pilot/smoothing/wishes.jsonl`, SHA-256 checked |
| Detector | refit in r3 into `results/detector-smoothed-v2/` | **frozen**: that `model.json`, SHA-256 checked, no refit |
| Smoke gate | 3 tasks × 9 conditions | 3 tasks × 5 conditions, with the r3 smoothing and the frozen detector |
| Identity check | generator and B3 equal R2b's | generator and B3 equal r3's **with only `model` replaced** |
| Analysis | `bootstrap`, `make analysis` | `wishrec.analysis.model_swap` (r5 against r3) and NoSolution causes |
| Results branch | `results/r3-pilot` | `results/r5-qwen14b` |

### What the swap changes

The runner builds one client per unit from the `VLLM_*` settings, and the loop sends every
chat call of that unit through it. The generator, the **stakeholder simulator** (H2's
`ask_stakeholder` and the H3/H3⁻ question pre-pass) and the **H3 self-check** therefore
all become Qwen3-14B. B3 would too, but it is not run. Unchanged: the smoothed wishes (8B,
from r3), the detector (the CPU `Qwen3-Embedding-0.6B` encoder and the fitted head), and so
the questions H3 and H3⁻ ask. A change in H2−H0 or H3−H0 can come from the generator
using answers better or from the stakeholder answering differently. H3⁻ asks the same
questions but withholds the answers, so H3−H3⁻ isolates the use of the 14B
stakeholder's answers.

No harness change was needed. With `VLLM_MODEL` taken from `configs/vllm.env`, section 8
of the notebook runs this command once per shard. `CONDITIONS` is the notebook's list of
the five primary conditions under their CLI names; H3⁻ keeps its CLI name from
`wishrec.harness.conditions`, as in r3 and r4.

```bash
python -m wishrec.harness.runner pilot --run-id r5-qwen14b --levels results/levels-v2 \
  --conditions "${CONDITIONS[@]}" --samples 3 --seed 20261121 --workers 2 \
  --shards 3 --shard 0 \
  --smoothed results/runs/r3-pilot/smoothing/wishes.jsonl \
  --detector results/detector-smoothed-v2/model.json --output results/runs/r5-qwen14b
```

The run config records the generator identity (with the model), the smoothing identity and
the detector identity, so the model is in `manifest.json`, and a resume under another model
is refused.

### Expected time and compute units

In r3, the five conditions used 53.2% of the summed unit time, which is **1.86 of the 3.503
shard-hours** (8B). Qwen3-14B-AWQ should be **about 1.5–2× slower** per unit. Decoding is
memory-bound, and the 14B weights are about 1.6× the 8B's (about 10 GB vs 6 GB). Prefill
scales with the parameters (14.8B vs 8.2B, 1.8×). The KV cache per token is only about 1.1×
larger (40 vs 36 layers, 8 KV heads each). With 2 workers, the batch stays small, so the
cache does not limit concurrency. The 14B model may also take fewer or shorter turns, which
pulls the factor down.

| step | ×1.5 | ×1.75 | ×2 |
| --- | --- | --- | --- |
| setup: clone, `uv sync`, data check, vLLM install, 14B download and start, endpoint check, 15-unit smoke | 0.4 h | 0.4 h | 0.5 h |
| run, 3 shards (1,500 units) | 2.8 h | 3.3 h | 3.7 h |
| report, analysis, push | 0.1 h | 0.1 h | 0.1 h |
| **total** | **≈ 3.3 h, 43 units** | **≈ 3.8 h, 49 units** | **≈ 4.3 h, 56 units** |

Units assume 13 compute units per A100-hour; r3 measured 12.2. The cost is $0 in paid APIs.
The smoke run measures the slowdown on its 15 units against the same r3 units and prints it.

### Compute cap

`COMPUTE_UNIT_CAP = 50` (at `COMPUTE_UNITS_PER_GPU_HOUR = 13`). Before each shard, the run
cell adds the connected hours so far (this session's wall time plus the timed steps of
earlier sessions), the next shard's estimate and a 0.15 h reserve for the report and the
push. If the total exceeds the cap, it stops before the shard. The shard estimate is the
measured hours per executed unit of an earlier shard or, before any shard, r3's
five-condition rate times `max(1.5, smoke slowdown)` (2.0 if the smoke gave no measurement).

`SHARDS = 3` equals `SAMPLES`. Units are planned in (condition, task, sample) order and
assigned by `index % SHARDS`, so each shard is exactly one sample index for every task and
condition. If the cap stops the run after one or two shards, every task has the same number
of complete samples, and `model_swap` can analyse it (with wider intervals): it compares r5 with
r3 restricted to the same sample indices, and the report states which indices ran. A capped
run is analysable only if every unit of its completed shards has a stored result: units that
ended in an API error have none, so retry them on resume first, otherwise `model_swap` refuses
(a planned task with no stored result). After a cap stop, cell 9 skips `model_swap` because
`PILOT_COMPLETE` is false, so run it by hand from the repository root, **before** the final
hand-back cell (or rerun that cell afterwards) so the zip and the results branch include it:

```bash
PYTHONPATH=src .venv/bin/python -m wishrec.analysis.model_swap results/runs/r5-qwen14b/results.jsonl \
  --baseline results/runs/r3-pilot/results.jsonl --expected-tasks 100 \
  --output-dir results/analysis-r5
```

Raising the cap, or finishing in another session, is the owner's
decision. Update `COMPUTE_UNITS_PER_GPU_HOUR` to the rate Colab shows
before starting.

### Analysis

After the run, cell 9 runs:

```bash
PYTHONPATH=src .venv/bin/python -m wishrec.analysis.model_swap results/runs/r5-qwen14b/results.jsonl \
  --baseline results/runs/r3-pilot/results.jsonl --expected-tasks 100 \
  --output-dir results/analysis-r5
```

It writes `model_swap.{json,md}`: per-condition pass@1 for both runs; the per-condition
r5−r3 difference paired by task; and B1−H0, H2−H0, H3−H0 and H3−H3⁻ within each run,
with their change. Every interval is a paired task-level percentile bootstrap from one
shared index matrix (2,000 resamples, seed 20261121, reusing `wishrec.harness.bootstrap`),
with no multiplicity correction. It refuses the comparison when the seed, the sample
indices, the levels, the turn cap, the question budget, the smoothing, the detector or the
generator settings (everything recorded except the model name and the endpoint address)
differ from r3's, or when an r5 task is not in r3. Both runs are restricted to the sample
indices r5 completed for every condition and task, so a run stopped after one or two
sample-index shards is paired with r3 on the same task and sample indices; uneven or partial
coverage is refused. `pass_at_1` is used as recorded, the pilot convention.

### Operator notes and CPU dry run

Operator setup, the vLLM fallback and the hand-back follow the r3 section. Replace `r3` with
`r5` in the Drive path (`MyDrive/wish-driven-r5/r5-results.zip`), in the branch
(`results/r5-qwen14b`) and in the zip name. Label the PR as exploratory.
`scripts/local_fake_dry_run.py --model-swap` runs this path on 3 pilot tasks against an
in-process fake endpoint with `VLLM_MODEL=Qwen/Qwen3-14B-AWQ`. It covers the reused smoothing,
the frozen detector, the `runner pilot` command above, the refusal to resume under another
model, the report and the comparison with r3.
