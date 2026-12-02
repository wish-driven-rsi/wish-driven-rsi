# r3 (v2) local fake-endpoint dry-run evidence (not a result)

This is a CPU-only check of the r3 operator path on the v2 data. It ran on 2026-12-02 with:

```bash
PYTHONPATH=src .venv/bin/python scripts/local_fake_dry_run.py \
  --levels results/levels-v2 --run-id r3-local-dry-run --samples 3 \
  --output-dir .local-dry-run-r3
```

The run used the committed `results/levels-v2/`: tasks SHA-256
`bdf4c367f530c05b49646cd80b69096db969b8af988b0309dae251d689c38efa`, parser protocol v2,
`visible_tests = inputs_only`. It also used the derived tests in `data/derived/levels-v2/` and
the real frozen `Qwen3-Embedding-0.6B` encoder on CPU. The endpoint was an in-process fake
OpenAI-compatible server, so no GPU, vLLM or paid API was used. The harness ran with the
JSON text transport, which v1 R2b selected on the A100.

| step | observed |
| --- | --- |
| levels check | derived files of all 1,100 v2 tasks present and hash-matched |
| endpoint probe | native `True`, text fallback `True`; dry-run transport `text` |
| smoothing | 600 records (train 500, pilot 100), 0 fallbacks, `complete: true`; the manifest records the v2 levels |
| detector refit | on the v2 smoothed train wishes; macro-F1 0.817, constraints AUROC 0.983; `tasks_sha256` is the v2 one; split 500/200/300/100 |
| 5-task × 9-condition × 3-sample run | 135/135 units over 2 config-stable shards (68, then 135 stored); `complete`; held-out tasks used 0 |
| run manifest | `levels` block names `results/levels-v2/tasks.jsonl` and its SHA-256; `config.levels_tasks_sha256` matches; generator temperature 0.7, top_p 0.95, thinking off, tool mode `text` |
| aggregate report | generated from the v2 records; 6,966 tokens, $0 paid API |
| paired bootstrap | 5 tasks, 9 contrasts |
| elapsed | 37.2 s with a warm encoder cache |

The fake endpoint always writes `def solution(*args, **kwargs): return None`. Every hidden
suite therefore fails with `ImportError`, and every pass rate is 0. That is the expected
output of a plumbing check, not a model, detector or pilot result. The five tasks are the
first HumanEval+ pilot tasks; the script avoids BigCodeBench so it does not need the
validation library set.

The detector numbers come from fake smoothing, which prefixes "A user asks:" to each raw
wish. They are not the r3 detector. The A100 run (`notebooks/colab_a100_r3.ipynb`) is the
operator's separate step.

Re-running the command regenerates `.local-dry-run-r3/` (gitignored). Only this summary is
committed.
