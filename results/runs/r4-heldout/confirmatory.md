# Held-out confirmatory analysis (preregistered)

- Source: `results/runs/r4-heldout/results.jsonl` (sha256 `31d31d71582cb77b02e5e92db453359b85cead7ecd0e474e8723de0b72f7c09d`); 300 tasks x 3 samples
- Paired percentile bootstrap, 2000 resamples, seed 20261121; Holm over the 4 primary contrasts at alpha 0.05
- Cap rule `preregistered`: capped units scored as failures (preregistration section 5)
- Capped units per condition: B1 102 (3 passes zeroed), DISCARD 112 (5 passes zeroed), H0 111 (7 passes zeroed), H2 134 (6 passes zeroed), H3 129 (3 passes zeroed)

| condition | pass@1 |
| --- | --- |
| B1 | 63.6 |
| DISCARD | 53.9 |
| H0 | 57.6 |
| H2 | 57.2 |
| H3 | 56.3 |

| contrast | difference (pp) | 95% CI (pp) | p | Holm p | Holm-level CI (pp) | decision |
| --- | --- | --- | --- | --- | --- | --- |
| B1-H0 | +6.0 | [+1.7, +10.6] | 0.0080 | 0.0320 | [+0.6, +11.7] | confirmed |
| H3-H0 | -1.2 | [-5.7, +3.2] | 0.6000 | 1.0000 | [-6.3, +3.9] | not confirmed |
| H2-H0 | -0.3 | [-3.3, +2.7] | 0.8060 | 1.0000 | [-3.3, +2.7] | not confirmed |
| H3-DISCARD | +2.4 | [-1.8, +6.8] | 0.2520 | 0.7560 | [-2.4, +7.7] | not confirmed |

## Claims

- gap_established: True
- clarification_recovers: False
- targeted_recovers: False
- generic_recovers: False
- answers_matter: False

## Recovery (descriptive; only when the gap is confirmed)

- H2: -0.056
- H3: -0.204
- DISCARD: -0.611

## Exploratory contrasts (unadjusted)

| contrast | difference (pp) | 95% CI (pp) |
| --- | --- | --- |
| H3-H2 | -0.9 | [-5.3, +3.3] |

## Deviation from the committed script

The confirmatory script committed with the preregistration did not apply section 5: it took each unit's recorded pass@1 as is, so a unit that hit the turn or context cap but whose final workspace passed the hidden tests counted as a pass. Section 5 scores such a unit as a failure. The script was fixed to follow the preregistration before any held-out statistic was computed (issue #63). The final-workspace rule is reported as a sensitivity analysis in `confirmatory_final_workspace.md`.
