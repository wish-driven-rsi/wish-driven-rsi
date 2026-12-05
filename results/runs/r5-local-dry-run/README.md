# r5 (exploratory model swap) local fake-endpoint dry-run evidence (not a result)

This is a CPU-only check of the exploratory r5 path
([`notebooks/colab_a100_r5_model_swap.ipynb`](../../../notebooks/colab_a100_r5_model_swap.ipynb)).
It ran on 2026-12-05 with:

```bash
PYTHONPATH=src .venv/bin/python scripts/local_fake_dry_run.py --model-swap \
  --levels results/levels-v2 --run-id r5-local-dry-run --tasks 3 --samples 3 \
  --output-dir .local-dry-run-r5
```

The run used the committed `results/levels-v2/` (tasks SHA-256
`bdf4c367f530c05b49646cd80b69096db969b8af988b0309dae251d689c38efa`) and its derived tests,
the committed r3 smoothed wishes and the frozen v2 detector with the real
`Qwen3-Embedding-0.6B` encoder on CPU. The endpoint was an in-process fake OpenAI-compatible
server that accepts any model name, with `VLLM_MODEL=Qwen/Qwen3-14B-AWQ`. No GPU, vLLM or
paid API was used. The harness ran with the JSON text transport, as r3 did.

| step | observed |
| --- | --- |
| levels check | derived files of all 1,100 v2 tasks present and hash-matched |
| endpoint probe | native `True`, text fallback `True`; dry-run transport `text` |
| smoothing | none; `results/runs/r3-pilot/smoothing/wishes.jsonl` used as is (SHA-256 `98cb4b44…`) |
| detector | none refit; `results/detector-smoothed-v2/model.json` used as is (SHA-256 `3982a38c…`) |
| `runner pilot` CLI | 3 pilot tasks × 5 conditions (B1, H0, H2, H3, DISCARD) × 3 samples, seed 20261121, 2 shards: 23, then 45/45 units, `complete` |
| run manifest | `config.generator.model` and `config.frontier.model` = `Qwen/Qwen3-14B-AWQ`; smoothing identity, detector identity and seed equal r3's |
| same run directory with `VLLM_MODEL=Qwen/Qwen3-8B-AWQ` | refused (config hash differs) |
| report | 45/45 units; held-out tasks 0 |
| `wishrec.analysis.model_swap` against r3 | 3 paired tasks; seed, sample indices, levels, turn cap, question budget, smoothing and detector checked equal; per-condition r5−r3 differences and the four contrasts computed |
| elapsed | 8.7 s with a warm encoder cache (110 s on the first run, which loads the encoder) |

The fake endpoint always writes `def solution(*args, **kwargs): return None`, so every r5 pass
rate is 0, and the r5−r3 differences (for example B1: r3 0.889, fake r5 0.000) only show that
the comparison is wired up. They are not a model result. The three tasks are the first
HumanEval+ pilot tasks by key (`HumanEval/101`, `/111`, `/114`).

Re-running the command regenerates `.local-dry-run-r5/` (gitignored). Only this summary is
committed.
