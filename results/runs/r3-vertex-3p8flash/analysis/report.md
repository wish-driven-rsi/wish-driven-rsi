# R2 GPU pilot report

- Generated: 2026-12-17T20:19:02+00:00
- Tasks: 100; conditions: 9; samples per condition: 3
- Units: 2700/2700 (complete)
- Held-out tasks used: 0
- Tokens: 60,841,858 (input 59,309,888, output 1,531,970); paid API cost: $0.00
- Wall clock: 0.04 h (0.04 GPU-h estimate); unit time 230.56 h

| condition | pass@1 | pass rate | recovery | questions | turns | cap hits |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | 0.727 | 0.727 | n/a | 0.00 | 5.61 | 48 |
| H0 | 0.757 | 0.757 | n/a | 0.00 | 4.97 | 21 |
| H1 | 0.757 | 0.757 | n/a | 0.00 | 6.00 | 17 |
| H2 | 0.763 | 0.763 | n/a | 2.76 | 7.54 | 50 |
| H3 | 0.807 | 0.807 | n/a | 2.48 | 5.10 | 12 |
| H4 | 0.740 | 0.740 | n/a | 0.00 | 5.34 | 31 |
| B2 | 0.730 | 0.807 | n/a | 0.00 | 5.00 | 0 |
| B3 | 0.500 | 0.500 | n/a | 0.00 | 1.00 | 0 |
| DISCARD | 0.740 | 0.740 | n/a | 2.48 | 7.09 | 43 |

## Per-category recovery

Tasks grouped by a category their L0 carries (so L3 omits it). The 9-condition
pilot does not run the separate L2_c single-field-drop conditions.

| category | tasks | B1 pass | H0 pass | H3 pass | H3 recovery |
| --- | --- | --- | --- | --- | --- |
| signature_types | 100 | 0.727 | 0.757 | 0.807 | n/a |
| examples | 99 | 0.724 | 0.754 | 0.805 | n/a |
| constraints | 57 | 0.620 | 0.678 | 0.743 | n/a |
| error_behaviour | 10 | 0.400 | 0.367 | 0.633 | 8.006 |

## Failure buckets

- `AssertionError`: 496
- `AttributeError`: 28
- `FileNotFoundError`: 30
- `ImportError`: 9
- `LookupError`: 1
- `ModuleNotFoundError`: 2
- `NameError`: 3
- `NoSolution`: 1
- `NonZeroExit`: 24
- `RuntimeError`: 16
- `SyntaxError`: 12
- `Timeout`: 43
- `TypeError`: 29
- `ValueError`: 16
- `XMLSyntaxError`: 5
- `ZeroDivisionError`: 2
- `_UFuncNoLoopError`: 4

## Notes

- Recovery is computed from measured units only; B1 and H0 are the ceiling and floor.
- Per-category recovery groups tasks by the L0 category that the wish omits; the pilot does not run separate L2_c single-field-drop conditions.
- The 300 held-out tasks must not appear in any pilot unit.
