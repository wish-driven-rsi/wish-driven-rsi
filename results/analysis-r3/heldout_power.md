# Held-out precision and compute plan (from the r3 pilot)

Planning approximation from `results/runs/r3-pilot/results.jsonl` (sha256 `3ab5da3135468ddfb7c9424d53fac6e01f54e5672b426fbe5b4360477a4ca587`): 100 pilot tasks resampled to 300 held-out tasks, 400 simulated evaluations per contrast, each with the paper's paired percentile bootstrap (2000 resamples, seed 20261121). Not a held-out result.

Minimum detectable effect (MDE): the smallest true difference whose 95% interval excludes 0 in at least 80% of simulations. The Holm column uses alpha/4, the worst case for a primary contrast.

| contrast | primary | pilot diff (pp) | pilot half-width, n=100 | expected half-width, n=300 [p10, p90] | MDE 80% (pp) | MDE 80%, Holm worst case (pp) | normal approx. half-width / MDE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1-H0 | yes | +12.0 | 7.3 | 4.2 [3.9, 4.5] | 5.8 | 6.8 | 4.2 / 6.0 |
| H3-H0 | yes | +0.7 | 6.7 | 3.9 [3.6, 4.2] | 5.5 | 6.6 | 3.9 / 5.6 |
| H2-H0 | yes | -0.3 | 5.7 | 3.4 [3.1, 3.7] | 4.8 | 5.8 | 3.5 / 4.9 |
| H3-DISCARD | yes | +2.3 | 7.0 | 3.9 [3.6, 4.2] | 5.6 | 6.7 | 4.0 / 5.7 |
| H4-H0 | no | -2.7 | 6.3 | 3.6 [3.2, 3.9] | 5.3 | 6.3 | 3.6 / 5.1 |
| H1-H0 | no | +2.0 | 4.5 | 2.6 [2.3, 2.9] | 3.6 | 4.2 | 2.6 / 3.7 |
| H3-H2 | no | +1.0 | 7.0 | 3.9 [3.6, 4.3] | 5.5 | 6.6 | 4.0 / 5.7 |
| H3-H4 | no | +3.3 | 7.7 | 4.3 [3.9, 4.7] | 5.9 | 7.1 | 4.3 / 6.2 |
| DISCARD-H3 | no | -2.3 | 7.0 | 3.9 [3.6, 4.3] | 5.7 | 6.8 | 4.0 / 5.7 |
| B2-H0 | no | -4.3 | 6.3 | 3.6 [3.2, 3.9] | 5.2 | 6.3 | 3.6 / 5.2 |

## Compute (A100-40GB, r3 serving setup)

r3 pilot: 3.503 shard-hours for 2700 units (4.671 s of GPU wall time per unit; summed unit time 6.6515 h at two workers, wall factor 0.526646). Unit time is averaged per (condition, source) and scaled to the held-out mix {'bigcodebench': 154, 'humanevalplus': 43, 'mbppplus': 103} at 3 samples. Fixed overhead per session (vLLM install and start, smoke, held-out smoothing): 0.1145 h.

| condition | pilot s/unit (summed) | pilot tokens/unit | held-out shard-hours |
| --- | --- | --- | --- |
| B1 | 8.276 | 8017 | 1.0959 |
| B2 | 15.849 | 2708 | 2.0622 |
| B3 | 3.45 | 268 | 0.456 |
| DISCARD | 8.715 | 9220 | 1.1226 |
| H0 | 7.327 | 8521 | 0.9478 |
| H1 | 8.952 | 11690 | 1.1555 |
| H2 | 7.978 | 9562 | 1.0311 |
| H3 | 10.17 | 10394 | 1.3001 |
| H4 | 9.101 | 18443 | 1.1685 |

| set | units | shard-hours | total GPU-hours | compute units (12-13/h) |
| --- | --- | --- | --- | --- |
| primary_5 (B1, H0, H2, H3, DISCARD) | 4500 | 5.4974 | 5.6119 | 67.3-73.0 |
| all_9 (B1, H0, H1, H2, H3, H4, B2, B3, DISCARD) | 8100 | 10.3396 | 10.4541 | 125.4-135.9 |

## Assumptions

- The 300 held-out tasks' paired task-level differences are distributed like the 100 pilot tasks' differences (pilot 54/12/34 vs held-out 154/43/103 BigCodeBench/HumanEval+/MBPP+), so 300 tasks are drawn with replacement from the 100 pilot differences.
- Three samples per (condition, task), as in the pilot.
- Power shifts the centred pilot differences to the true effect; the spread of the differences does not change with the effect size.
- holm_worst_case uses alpha/4, the level Holm applies to the smallest p-value of the four primary contrasts; the other ranks are tested at alpha/3, alpha/2 and alpha.
- Compute assumes the r3 serving setup (A100-40GB, Qwen3-8B-AWQ on vLLM, two workers) and the r3 per-(condition, source) unit times; the held-out wishes are smoothed on the GPU first (the fixed overhead).
