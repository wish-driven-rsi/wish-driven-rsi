# r5-qwen14b pilot report

- Generated: 2026-12-05T23:30:48+00:00
- Tasks: 100; conditions: 5; samples per condition: 3
- Units: 1500/1500 (complete)
- Held-out tasks used: 0
- Tokens: 11,964,672 (input 11,212,938, output 751,734); paid API cost: $0.00
- Wall clock: 1.94 h (1.94 GPU-h estimate); unit time 3.85 h

| condition | pass@1 | pass rate | recovery | questions | turns | cap hits | context caps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | 0.657 | 0.657 | 1.000 | 0.00 | 4.23 | 16 | 0 |
| H0 | 0.533 | 0.533 | 0.000 | 0.00 | 4.30 | 18 | 0 |
| H2 | 0.583 | 0.583 | 0.405 | 3.18 | 7.24 | 34 | 0 |
| H3 | 0.517 | 0.517 | -0.135 | 2.57 | 4.53 | 14 | 0 |
| DISCARD | 0.493 | 0.493 | -0.324 | 2.57 | 4.44 | 12 | 0 |

## Per-category recovery

Tasks grouped by a category their L0 carries (so L3 omits it). The 9-condition
pilot does not run the separate L2_c single-field-drop conditions.

| category | tasks | B1 pass | H0 pass | H3 pass | H3 recovery |
| --- | --- | --- | --- | --- | --- |
| signature_types | 100 | 0.657 | 0.533 | 0.517 | -0.135 |
| examples | 100 | 0.657 | 0.533 | 0.517 | -0.135 |
| constraints | 54 | 0.630 | 0.481 | 0.463 | -0.125 |
| error_behaviour | 10 | 0.700 | 0.333 | 0.600 | 0.727 |

## Failure buckets

- `AssertionError`: 502
- `AttributeError`: 22
- `FileExistsError`: 3
- `FileNotFoundError`: 6
- `IndexError`: 11
- `KeyError`: 3
- `LookupError`: 5
- `NameError`: 3
- `NoSolution`: 12
- `NonZeroExit`: 2
- `SyntaxError`: 4
- `Timeout`: 15
- `TypeError`: 31
- `ValueError`: 28
- `XMLSyntaxError`: 8
- `ZeroDivisionError`: 10

## Notes

- Recovery is computed from measured units only; B1 and H0 are the ceiling and floor.
- Per-category recovery groups tasks by the L0 category that the wish omits; the pilot does not run separate L2_c single-field-drop conditions.
- The 300 held-out tasks must not appear in any pilot unit.
