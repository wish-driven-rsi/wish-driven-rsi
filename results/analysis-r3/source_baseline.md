# Source-only baseline for the silence detector

500 train tasks, 5 outer folds (seed 20261121), out-of-fold scores. Source-only = Laplace-smoothed per-source label rate on each training fold.

| label | positives | source-only AUROC | encoder AUROC (cal.) | encoder AUROC (raw) | raw, centred by source | source-only AP | encoder AP (cal.) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| examples | 499 | 0.876 | 0.189 | 0.724 | 0.591 | 1.000 | 0.996 |
| constraints | 265 | 0.994 | 0.981 | 0.982 | 0.663 | 0.995 | 0.987 |
| error_behaviour | 71 | 0.730 | 0.790 | 0.798 | 0.637 | 0.230 | 0.468 |

## Encoder AUROC within each source (calibrated / raw; positives of n)

| label | bigcodebench | humanevalplus | mbppplus |
| --- | --- | --- | --- |
| examples | — / — (256/256) | 0.183 / 0.662 (71/72) | — / — (172/172) |
| constraints | — / — (256/256) | 0.623 / 0.623 (9/72) | — / — (0/172) |
| error_behaviour | 0.654 / 0.656 (68/256) | 0.715 / 0.729 (3/72) | — / — (0/172) |

## Label rate by source

| source | n | examples | constraints | error_behaviour |
| --- | --- | --- | --- | --- |
| bigcodebench | 256 | 1.00 | 1.00 | 0.27 |
| humanevalplus | 72 | 0.99 | 0.12 | 0.04 |
| mbppplus | 172 | 1.00 | 0.00 | 0.00 |

AUROC is undefined (—) when a source has only one class for a label.
