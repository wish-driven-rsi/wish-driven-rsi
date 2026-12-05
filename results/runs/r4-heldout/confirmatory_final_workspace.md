# Held-out confirmatory analysis: final-workspace sensitivity (not preregistered)

- Source: `results/runs/r4-heldout/results.jsonl` (sha256 `31d31d71582cb77b02e5e92db453359b85cead7ecd0e474e8723de0b72f7c09d`); 300 tasks x 3 samples
- Paired percentile bootstrap, 2000 resamples, seed 20261121; Holm over the 4 primary contrasts at alpha 0.05
- Cap rule `final_workspace`: capped units keep their final-workspace hidden-test outcome
- Capped units per condition: B1 102 (0 passes zeroed), DISCARD 112 (0 passes zeroed), H0 111 (0 passes zeroed), H2 134 (0 passes zeroed), H3 129 (0 passes zeroed)

| condition | pass@1 |
| --- | --- |
| B1 | 63.9 |
| DISCARD | 54.4 |
| H0 | 58.3 |
| H2 | 57.9 |
| H3 | 56.7 |

| contrast | difference (pp) | 95% CI (pp) | p | Holm p | Holm-level CI (pp) | decision |
| --- | --- | --- | --- | --- | --- | --- |
| B1-H0 | +5.6 | [+1.2, +10.1] | 0.0110 | 0.0440 | [+0.1, +11.4] | confirmed |
| H3-H0 | -1.7 | [-6.0, +2.7] | 0.4590 | 0.9180 | [-6.7, +3.4] | not confirmed |
| H2-H0 | -0.4 | [-3.4, +2.6] | 0.7530 | 0.9180 | [-3.4, +2.6] | not confirmed |
| H3-DISCARD | +2.2 | [-2.0, +6.6] | 0.3060 | 0.9180 | [-2.7, +7.4] | not confirmed |

## Claims

- gap_established: True
- clarification_recovers: False
- targeted_recovers: False
- generic_recovers: False
- answers_matter: False

## Recovery (descriptive; only when the gap is confirmed)

- H2: -0.080
- H3: -0.300
- DISCARD: -0.700

## Exploratory contrasts (unadjusted)

| contrast | difference (pp) | 95% CI (pp) |
| --- | --- | --- |
| H3-H2 | -1.2 | [-5.6, +3.1] |
