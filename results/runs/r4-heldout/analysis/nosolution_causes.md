# Why loop units ended without a solution

4500 completed units of run `r4-heldout`. A NoSolution unit never wrote `solution.py`; the cause is how its last generator turn ended. Harness-terminated causes are `truncated_output`, `unparseable_tool_json`, `prose_reply`, `empty_reply`.

| condition | failures | NoSolution | turn_cap | context_cap | NoSolution after stub passed visible tests |
| --- | --- | --- | --- | --- | --- |
| B1 | 325 | 7 | 6 | 1 | 0 |
| H0 | 375 | 4 | 3 | 1 | 0 |
| H2 | 379 | 8 | 8 | 0 | 0 |
| H3 | 390 | 11 | 11 | 0 | 0 |
| H3⁻ | 410 | 8 | 7 | 1 | 0 |
| **total** | | 38 | 35 | 3 | 0 |

JSON errors among `unparseable_tool_json`: none.

## pass@1 sensitivity (descriptive, not a corrected result)

| condition | pass@1 as recorded | excluded units | pass@1 excluding them |
| --- | --- | --- | --- |
| B1 | 0.639 | 0 | 0.639 |
| H0 | 0.583 | 0 | 0.583 |
| H2 | 0.579 | 0 | 0.579 |
| H3 | 0.567 | 0 | 0.567 |
| H3⁻ | 0.544 | 0 | 0.544 |

Excluding units changes the denominator and assumes nothing about how they would have scored; it bounds how much the termination rule could move each condition.
