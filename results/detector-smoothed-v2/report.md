# R3 five-label silence detector

- Created: 2026-12-03T00:07:54+00:00
- Git commit: `78aad0b1936705f5179323ad8457e57430724470` (dirty)
- Data: 500 train tasks, split {'evolution': 200, 'train': 500, 'pilot': 100, 'heldout': 300}; held-out used: 0.
- Encoder: frozen `Qwen/Qwen3-Embedding-0.6B` (revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`), 1024-d, CPU.
- Head: linear 1024->5, BCE + L2, 600 full-batch AdamW steps, seed 20261121; deployed L2=0.1.

Label: 1 when the category has content in the full L0 specification, i.e. the wish
omits information the stakeholder can supply. `error_behaviour` has 71 positives in the 500 train tasks (146 across all 1,100 kept tasks); its metrics are reported, not declared undefined.

## Out-of-fold detection (5 folds, inner-fold L2/Platt calibration)

| method | macro-F1 | macro-F1 (varying labels) | AUROC examples | AUROC constraints | AUROC error | Brier | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| prior | 0.738 | 0.564 | 0.099 | 0.455 | 0.421 | 0.0749 | 0.0000 |
| tfidf | 0.802 | 0.670 | 0.688 | 0.982 | 0.745 | 0.0324 | 0.0058 |
| encoder | 0.819 | 0.699 | 0.189 | 0.981 | 0.790 | 0.0298 | 0.0094 |

## Per-category AUROC and Brier (encoder, calibrated OOF)

| category | positives | prevalence | AUROC | AP | F1@0.5 | Brier | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| intent | 500 | 1.0000 | n/a | n/a | 1.000 | 0.0000 | 0.0025 |
| signature_types | 500 | 1.0000 | n/a | n/a | 1.000 | 0.0000 | 0.0025 |
| examples | 499 | 0.9980 | 0.189 | 0.996 | 0.999 | 0.0020 | 0.0014 |
| constraints | 265 | 0.5300 | 0.981 | 0.987 | 0.943 | 0.0464 | 0.0209 |
| error_behaviour | 71 | 0.1420 | 0.790 | 0.468 | 0.154 | 0.1003 | 0.0263 |

## H3 question policy

Score = calibrated presence probability x utility; one global threshold is
calibrated on deployed-style OOF scores and each task is clamped to 2-3 questions.

- Utility: {'intent': 0.0, 'signature_types': 0.5, 'examples': 0.2, 'constraints': 1.0, 'error_behaviour': 1.0}
- Threshold: 0.1993; mean questions 2.47; distribution {'2': 265, '3': 235}.
- Informative-pair precision 0.900, recall 0.605, utility recall 0.899.
- Selection rate by category: intent 0.00, signature_types 1.00, examples 0.61, constraints 0.58, error_behaviour 0.28

## R3 limitations

- The encoder is frozen and the head is a single linear layer; there is no
  fine-tuning. The reported OOF numbers are the detector evidence, not a pilot
  result.
- The `error_behaviour` F1 at the default 0.5 threshold is 0.154 because its
  calibrated probability stays near the 14.2% base rate; AUROC and average
  precision are the informative ranking metrics for that label.
- Platt calibration is fitted on nested out-of-fold predictions of the train split;
  the 300 held-out and 100 pilot tasks are untouched.

- This artifact is the R2 refit: the 500 train wishes were smoothed by the
  generator endpoint and the frozen encoder/training recipe are unchanged.