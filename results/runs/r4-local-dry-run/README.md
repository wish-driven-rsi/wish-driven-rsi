# r4 (held-out) local fake-endpoint dry-run evidence (not a result)

This is a CPU-only check of the preregistered held-out path
([`docs/preregistration-heldout.md`](../../../docs/preregistration-heldout.md)). It ran on
2026-12-04 with:

```bash
PYTHONPATH=src .venv/bin/python scripts/local_fake_dry_run.py --heldout \
  --levels results/levels-v2 --samples 3 --output-dir .local-dry-run-r4
```

The run used the committed `results/levels-v2/` (tasks SHA-256
`bdf4c367f530c05b49646cd80b69096db969b8af988b0309dae251d689c38efa`) and its derived tests.
It used the frozen `results/detector-smoothed-v2/model.json` (SHA-256
`3982a38c3f3280d776b8450e58425ea17a1682a1361e962d52ac05c74b09a3ab`) with the real
`Qwen3-Embedding-0.6B` encoder on CPU. The endpoint was an in-process fake OpenAI-compatible
server, so no GPU, vLLM or paid API was used, and no model saw a held-out wish. The harness
ran with the JSON text transport, as r3 did.

| step | observed |
| --- | --- |
| levels check | derived files of all 1,100 v2 tasks present and hash-matched |
| endpoint probe | native `True`, text fallback `True`; dry-run transport `text` |
| preregistration | accepted: names `r4-heldout`, the levels SHA-256 and the detector SHA-256 |
| held-out smoothing | 5 records (split `heldout`), 0 fallbacks; the manifest records the preregistration |
| detector | frozen v2 file, SHA-256 checked; no refit |
| `run_final` | 5 held-out tasks × 5 conditions (B1, H0, H2, H3, DISCARD) × 3 samples, seed 20261204, 2 shards: 38, then 75/75 units, `complete` |
| run manifest | `config.split = heldout`; `config.preregistration.sha256` and `detector_file_sha256` recorded |
| `--force` on the existing run | refused |
| report | 75/75 units; held-out tasks 5 (every unit is held-out by design) |
| confirmatory analysis | the four primary contrasts were computed; all `not confirmed` (all-zero stub) |
| elapsed | 40.4 s with a warm encoder cache |

The fake endpoint always writes `def solution(*args, **kwargs): return None`, so every pass
rate is 0. That is the expected output of a plumbing check, not a model, detector or
held-out result. The five tasks are the first HumanEval+ held-out tasks by key. The
preregistration (section 7) lists this dry run as the only pre-run contact with held-out
tasks.

Re-running the command regenerates `.local-dry-run-r4/` (gitignored). Only this summary is
committed.
