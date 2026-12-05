# r3-pilot pilot report

- Generated: 2026-12-04T11:06:29+00:00
- Tasks: 100; conditions: 9; samples per condition: 3
- Units: 2700/2700 (complete)
- Held-out tasks used: 0
- Tokens: 23,646,785 (input 22,118,806, output 1,527,979); paid API cost: $0.00
- Wall clock: 3.5 h (3.5 GPU-h estimate); unit time 6.65 h

| condition | pass@1 | pass rate | recovery | questions | turns | cap hits | context caps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | 0.663 | 0.663 | 1.000 | 0.00 | 4.67 | 33 | 0 |
| H0 | 0.543 | 0.543 | 0.000 | 0.00 | 5.01 | 47 | 1 |
| H1 | 0.563 | 0.563 | 0.167 | 0.00 | 6.78 | 33 | 0 |
| H2 | 0.540 | 0.540 | -0.028 | 2.96 | 7.22 | 39 | 0 |
| H3 | 0.550 | 0.550 | 0.056 | 2.57 | 4.76 | 31 | 0 |
| H4 | 0.517 | 0.517 | -0.222 | 0.00 | 4.96 | 47 | 1 |
| B2 | 0.500 | 0.557 | -0.361 | 0.00 | 5.00 | 0 | 0 |
| B3 | 0.310 | 0.310 | -1.944 | 0.00 | 1.00 | 0 | 0 |
| DISCARD | 0.527 | 0.527 | -0.138 | 2.57 | 4.87 | 38 | 0 |

## Per-category recovery

Tasks grouped by a category their L0 carries (so L3 omits it). The 9-condition
pilot does not run the separate L2_c single-field-drop conditions.

| category | tasks | B1 pass | H0 pass | H3 pass | H3 recovery |
| --- | --- | --- | --- | --- | --- |
| signature_types | 100 | 0.663 | 0.543 | 0.550 | 0.056 |
| examples | 100 | 0.663 | 0.543 | 0.550 | 0.056 |
| constraints | 54 | 0.673 | 0.481 | 0.494 | 0.064 |
| error_behaviour | 10 | 0.833 | 0.400 | 0.467 | 0.154 |

## Failure buckets

- `AssertionError`: 966
- `AttributeError`: 64
- `FileExistsError`: 3
- `FileNotFoundError`: 8
- `IndexError`: 3
- `KeyError`: 5
- `NameError`: 9
- `NoSolution`: 18
- `NonZeroExit`: 2
- `SyntaxError`: 5
- `Timeout`: 29
- `TypeError`: 87
- `ValueError`: 62
- `XMLSyntaxError`: 8

- 2 unit(s) ended at the model's context-length cap; like the turn cap this is a budget limit, so they are scored on their final workspace.

## Notes

- Recovery is computed from measured units only; B1 and H0 are the ceiling and floor.
- Per-category recovery groups tasks by the L0 category that the wish omits; the pilot does not run separate L2_c single-field-drop conditions.
- The 300 held-out tasks must not appear in any pilot unit.
