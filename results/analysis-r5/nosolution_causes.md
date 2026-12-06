# Why loop units ended without a solution

1500 completed pilot units. A NoSolution unit never wrote `solution.py`; the cause is how its last generator turn ended. Harness-terminated causes are `truncated_output`, `unparseable_tool_json`, `prose_reply`, `empty_reply`.

| condition | failures | NoSolution | turn_cap | NoSolution after stub passed visible tests |
| --- | --- | --- | --- | --- |
| B1 | 103 | 4 | 4 | 0 |
| H0 | 140 | 2 | 2 | 0 |
| H2 | 125 | 1 | 1 | 0 |
| H3 | 145 | 2 | 2 | 0 |
| H3⁻ | 152 | 3 | 3 | 0 |
| **total** | | 12 | 12 | 0 |

JSON errors among `unparseable_tool_json`: none.

## pass@1 sensitivity (descriptive, not a corrected result)

| condition | pass@1 as recorded | excluded units | pass@1 excluding them |
| --- | --- | --- | --- |
| B1 | 0.657 | 0 | 0.657 |
| H0 | 0.533 | 0 | 0.533 |
| H2 | 0.583 | 0 | 0.583 |
| H3 | 0.517 | 0 | 0.517 |
| H3⁻ | 0.493 | 0 | 0.493 |

Excluding units changes the denominator and assumes nothing about how they would have scored; it bounds how much the termination rule could move each condition.
