# r3-pilot paired task-level bootstrap

- Generated: 2026-12-04T11:57:54+00:00
- Source: `results/runs/r3-pilot/results.jsonl` (sha256 `3ab5da3135468ddfb7c9424d53fac6e01f54e5672b426fbe5b4360477a4ca587`)
- 100 tasks; samples per task [3]; 2000 resamples; seed 20261121
- Per-category grouping: `results/runs/r3-pilot/summary.json` (sha256 `c3e04b04eb3fc0cf120a5cfcc3a5f5ebcd20a8c12b0e38c757575318cd39c510`)

| condition | pass@1 | tasks | units |
| --- | --- | --- | --- |
| B1 | 66.3 | 100 | 300 |
| B2 | 50.0 | 100 | 300 |
| B3 | 31.0 | 100 | 300 |
| DISCARD | 52.7 | 100 | 300 |
| H0 | 54.3 | 100 | 300 |
| H1 | 56.3 | 100 | 300 |
| H2 | 54.0 | 100 | 300 |
| H3 | 55.0 | 100 | 300 |
| H4 | 51.7 | 100 | 300 |

| contrast | difference (pp) | 95% CI (pp) | excludes 0 |
| --- | --- | --- | --- |
| B1-H0 | +12.0 | [+4.7, +19.3] | yes |
| H2-H0 | -0.3 | [-6.0, +5.3] | no |
| H3-H0 | +0.7 | [-6.0, +7.3] | no |
| H4-H0 | -2.7 | [-9.0, +3.7] | no |
| H1-H0 | +2.0 | [-2.3, +6.7] | no |
| H3-H2 | +1.0 | [-6.0, +8.0] | no |
| H3-H4 | +3.3 | [-4.3, +11.0] | no |
| DISCARD-H3 | -2.3 | [-9.3, +4.7] | no |
| B2-H0 | -4.3 | [-11.0, +1.7] | no |

## Per-category grouping

From `summary.json`: tasks grouped by an L0 category their wish omits (categories overlap).

| category | tasks | B1 | H0 | H2 | H3 | H4 | H3 recovery |
| --- | --- | --- | --- | --- | --- | --- | --- |
| constraints | 54 | 67.3 | 48.1 | 49.4 | 49.4 | 46.3 | 0.064 |
| error_behaviour | 10 | 83.3 | 40.0 | 40.0 | 46.7 | 50.0 | 0.154 |
| examples | 100 | 66.3 | 54.3 | 54.0 | 55.0 | 51.7 | 0.056 |
| signature_types | 100 | 66.3 | 54.3 | 54.0 | 55.0 | 51.7 | 0.056 |

## Notes

- Task-level means average each task's three samples; B2 uses pass@1, the first of its five direct samples.
- The same resample of the 100 tasks is reused for every contrast.
- The 300 held-out tasks are absent from the pilot results.
- The per-category grouping is copied from summary.json because the unit table carries no category labels; its condition pass rates were checked against results.jsonl.
