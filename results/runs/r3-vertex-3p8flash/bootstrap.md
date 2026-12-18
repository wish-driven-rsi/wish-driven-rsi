# R2b paired task-level bootstrap

- Generated: 2026-12-17T20:19:03+00:00
- Source: `/private/tmp/sa_final/results/runs/r3-vertex-3p8flash/results.jsonl` (sha256 `e80a3a18316d9227ec648aeca78aab756165c9e632771e77e7c54210fe05121e`)
- 100 tasks; samples per task [3]; 2000 resamples; seed 20261121
- Per-category grouping: `/private/tmp/sa_final/results/runs/r3-vertex-3p8flash/analysis/summary.json` (sha256 `24d9339aec2c81ae149b6cfaebfb4f94271212f88264a938a91c4b258b0821e9`)

| condition | pass@1 | tasks | units |
| --- | --- | --- | --- |
| B1 | 72.7 | 100 | 300 |
| B2 | 73.0 | 100 | 300 |
| B3 | 50.0 | 100 | 300 |
| DISCARD | 74.0 | 100 | 300 |
| H0 | 75.7 | 100 | 300 |
| H1 | 75.7 | 100 | 300 |
| H2 | 76.3 | 100 | 300 |
| H3 | 80.7 | 100 | 300 |
| H4 | 74.0 | 100 | 300 |

| contrast | difference (pp) | 95% CI (pp) | excludes 0 |
| --- | --- | --- | --- |
| B1-H0 | -3.0 | [-10.0, +3.3] | no |
| H2-H0 | +0.7 | [-5.3, +7.3] | no |
| H3-H0 | +5.0 | [-0.7, +11.0] | no |
| H4-H0 | -1.7 | [-6.0, +2.3] | no |
| H1-H0 | +0.0 | [-3.3, +3.3] | no |
| H3-H2 | +4.3 | [-1.0, +9.7] | no |
| H3-H4 | +6.7 | [-0.7, +13.7] | no |
| DISCARD-H3 | -6.7 | [-13.0, -0.3] | yes |
| B2-H0 | -2.7 | [-6.0, +0.0] | no |

## Per-category grouping

From `summary.json`: tasks grouped by an L0 category their wish omits (categories overlap).

| category | tasks | B1 | H0 | H2 | H3 | H4 | H3 recovery |
| --- | --- | --- | --- | --- | --- | --- | --- |
| constraints | 57 | 62.0 | 67.8 | 69.0 | 74.3 | 64.9 | n/a |
| error_behaviour | 10 | 40.0 | 36.7 | 60.0 | 63.3 | 36.7 | 8.006 |
| examples | 99 | 72.4 | 75.4 | 76.1 | 80.5 | 73.7 | n/a |
| signature_types | 100 | 72.7 | 75.7 | 76.3 | 80.7 | 74.0 | n/a |

## Notes

- Task-level means average each task's three samples; B2 uses pass@1, the first of its five direct samples.
- The same resample of the 100 tasks is reused for every contrast.
- The 300 held-out tasks are absent from the pilot results.
- The per-category grouping is copied from summary.json because the unit table carries no category labels; its condition pass rates were checked against results.jsonl.
