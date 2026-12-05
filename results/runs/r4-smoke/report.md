# Harness run

- Run: `r4-smoke`
- Tasks: 3
- Conditions: B1, H0, H2, H3, DISCARD
- Units: 15/15 (complete)
- Smoothed wishes: `98cb4b444bbb5ec8dfd99a5188901a0a95f1c38bbf03ca31f1c9e6549c06111f`

| condition | passed | pass@1 | avg turns | avg questions | cap hits | context caps | buckets |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | 2/3 | 0.6667 | 3.0 | 0.0 | 0 | 0 | TypeError:1 |
| H0 | 0/3 | 0.0 | 5.0 | 0.0 | 0 | 0 | AssertionError:2, XMLSyntaxError:1 |
| H2 | 1/3 | 0.3333 | 8.33 | 3.67 | 0 | 0 | AssertionError:1, NonZeroExit:1 |
| H3 | 2/3 | 0.6667 | 6.0 | 2.67 | 1 | 0 | AssertionError:1 |
| DISCARD | 1/3 | 0.3333 | 6.0 | 2.67 | 1 | 0 | AssertionError:2 |

Only the development split may be used for a pilot; held-out results belong to
the final R3 report.
