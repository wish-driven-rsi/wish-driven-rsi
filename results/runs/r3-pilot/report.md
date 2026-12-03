# R2 GPU pilot report

- Generated: 2026-12-03T03:53:39+00:00
- Tasks: 100; conditions: 9; samples per condition: 3
- Units: 2698/2700 (INCOMPLETE)
- Held-out tasks used: 0
- Tokens: 23,460,698 (input 21,959,843, output 1,500,855); paid API cost: $0.00
- Wall clock: 0.06 h (0.06 GPU-h estimate); unit time 6.6 h

| condition | pass@1 | pass rate | recovery | questions | turns | cap hits |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | 0.663 | 0.663 | 1.000 | 0.00 | 4.67 | 33 |
| H0 | 0.545 | 0.545 | 0.000 | 0.00 | 4.99 | 47 |
| H1 | 0.563 | 0.563 | 0.153 | 0.00 | 6.78 | 33 |
| H2 | 0.540 | 0.540 | -0.044 | 2.96 | 7.22 | 39 |
| H3 | 0.550 | 0.550 | 0.041 | 2.57 | 4.76 | 31 |
| H4 | 0.518 | 0.518 | -0.227 | 0.00 | 4.95 | 47 |
| B2 | 0.500 | 0.557 | -0.383 | 0.00 | 5.00 | 0 |
| B3 | 0.310 | 0.310 | -1.992 | 0.00 | 1.00 | 0 |
| DISCARD | 0.527 | 0.527 | -0.157 | 2.57 | 4.87 | 38 |

## Per-category recovery

Tasks grouped by a category their L0 carries (so L3 omits it). The 9-condition
pilot does not run the separate L2_c single-field-drop conditions.

| category | tasks | B1 pass | H0 pass | H3 pass | H3 recovery |
| --- | --- | --- | --- | --- | --- |
| signature_types | 100 | 0.663 | 0.545 | 0.550 | 0.041 |
| examples | 100 | 0.663 | 0.545 | 0.550 | 0.041 |
| constraints | 54 | 0.673 | 0.484 | 0.494 | 0.049 |
| error_behaviour | 10 | 0.833 | 0.400 | 0.467 | 0.154 |

## Failure buckets

- `AssertionError`: 966
- `AttributeError`: 64
- `FileExistsError`: 3
- `FileNotFoundError`: 8
- `IndexError`: 3
- `KeyError`: 5
- `NameError`: 9
- `NoSolution`: 16
- `NonZeroExit`: 2
- `SyntaxError`: 5
- `Timeout`: 29
- `TypeError`: 87
- `ValueError`: 62
- `XMLSyntaxError`: 8

## Missing units

- H0: 299/300 completed
- H4: 299/300 completed

- 2 unit(s) ended in an API error and are counted as missing, not as failures; resume the run to re-execute them.

## Notes

- Recovery is computed from measured units only; B1 and H0 are the ceiling and floor.
- Per-category recovery groups tasks by the L0 category that the wish omits; the pilot does not run separate L2_c single-field-drop conditions.
- The 300 held-out tasks must not appear in any pilot unit.
