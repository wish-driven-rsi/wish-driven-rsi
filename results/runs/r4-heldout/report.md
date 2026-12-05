# r4-heldout pilot report

- Generated: 2026-12-05T08:16:28+00:00
- Tasks: 300; conditions: 5; samples per condition: 3
- Units: 4500/4500 (complete)
- Held-out tasks used: 300
- Tokens: 43,780,220 (input 41,228,694, output 2,551,526); paid API cost: $0.00
- Wall clock: 4.67 h (4.67 GPU-h estimate); unit time 9.23 h

| condition | pass@1 | pass rate | recovery | questions | turns | cap hits | context caps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | 0.639 | 0.639 | 1.000 | 0.00 | 4.75 | 101 | 1 |
| H0 | 0.583 | 0.583 | 0.000 | 0.00 | 4.94 | 110 | 1 |
| H2 | 0.579 | 0.579 | -0.079 | 2.87 | 7.11 | 134 | 0 |
| H3 | 0.567 | 0.567 | -0.299 | 2.52 | 5.17 | 129 | 0 |
| DISCARD | 0.544 | 0.544 | -0.700 | 2.52 | 5.25 | 111 | 1 |

## Per-category recovery

Tasks grouped by a category their L0 carries (so L3 omits it). The 9-condition
pilot does not run the separate L2_c single-field-drop conditions.

| category | tasks | B1 pass | H0 pass | H3 pass | H3 recovery |
| --- | --- | --- | --- | --- | --- |
| signature_types | 300 | 0.639 | 0.583 | 0.567 | -0.299 |
| examples | 298 | 0.639 | 0.581 | 0.566 | -0.249 |
| constraints | 161 | 0.571 | 0.489 | 0.420 | -0.825 |
| error_behaviour | 46 | 0.514 | 0.319 | 0.427 | 0.555 |

## Failure buckets

- `AssertionError`: 1427
- `AttributeError`: 37
- `EmptyDataError`: 3
- `FileNotFoundError`: 18
- `ImportError`: 1
- `IndexError`: 37
- `KeyError`: 28
- `LinAlgError`: 1
- `LookupError`: 1
- `NameError`: 25
- `NoSolution`: 38
- `NonZeroExit`: 10
- `OperationalError`: 2
- `RuntimeError`: 4
- `SyntaxError`: 33
- `Timeout`: 30
- `TypeError`: 51
- `ValueError`: 133

- 3 unit(s) ended at the model's context-length cap; like the turn cap this is a budget limit, so they are scored on their final workspace.

## Notes

- Recovery is computed from measured units only; B1 and H0 are the ceiling and floor.
- Per-category recovery groups tasks by the L0 category that the wish omits; the pilot does not run separate L2_c single-field-drop conditions.
- The 300 held-out tasks must not appear in any pilot unit.
