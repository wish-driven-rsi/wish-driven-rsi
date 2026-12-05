# Why loop units ended without a solution

2700 completed units of run `r3-pilot`. A NoSolution unit never wrote `solution.py`; the cause is how its last generator turn ended. Harness-terminated causes are `truncated_output`, `unparseable_tool_json`, `prose_reply`, `empty_reply`.

| condition | failures | NoSolution | turn_cap | context_cap | NoSolution after stub passed visible tests |
| --- | --- | --- | --- | --- | --- |
| B1 | 101 | 2 | 2 | 0 | 0 |
| H0 | 137 | 4 | 3 | 1 | 0 |
| H1 | 131 | 3 | 3 | 0 | 0 |
| H2 | 138 | 3 | 3 | 0 | 0 |
| H4 | 145 | 2 | 1 | 1 | 0 |
| H3⁻ | 142 | 4 | 4 | 0 | 0 |
| **total** | | 18 | 16 | 2 | 0 |

JSON errors among `unparseable_tool_json`: none.

## pass@1 sensitivity (descriptive, not a corrected result)

| condition | pass@1 as recorded | excluded units | pass@1 excluding them |
| --- | --- | --- | --- |
| B1 | 0.663 | 0 | 0.663 |
| H0 | 0.543 | 0 | 0.543 |
| H1 | 0.563 | 0 | 0.563 |
| H2 | 0.540 | 0 | 0.540 |
| H3 | 0.550 | 0 | 0.550 |
| H4 | 0.517 | 0 | 0.517 |
| B2 | 0.500 | 0 | 0.500 |
| B3 | 0.310 | 0 | 0.310 |
| H3⁻ | 0.527 | 0 | 0.527 |

Excluding units changes the denominator and assumes nothing about how they would have scored; it bounds how much the termination rule could move each condition.
