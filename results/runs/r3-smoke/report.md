# Harness run

- Run: `r3-smoke`
- Tasks: 3
- Conditions: B1, H0, H1, H2, H3, H4, B2, B3, DISCARD
- Units: 27/27 (complete)
- Smoothed wishes: `d968a83c3d01f71c6e2cd9c62604f84f0c561ffdd7e3909cac5a488daf98d89e`

| condition | passed | pass@1 | avg turns | avg questions | cap hits | buckets |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | 2/3 | 0.6667 | 3.0 | 0.0 | 0 | TypeError:1 |
| H0 | 0/3 | 0.0 | 9.0 | 0.0 | 2 | AssertionError:2, ValueError:1 |
| H1 | 0/3 | 0.0 | 4.67 | 0.0 | 0 | AssertionError:2, XMLSyntaxError:1 |
| H2 | 1/3 | 0.3333 | 8.33 | 3.67 | 0 | AssertionError:1, NonZeroExit:1 |
| H3 | 3/3 | 1.0 | 8.33 | 3.0 | 1 | — |
| H4 | 0/3 | 0.0 | 12.0 | 0.0 | 2 | AssertionError:3 |
| B2 | 1/3 | 0.0 | 5.0 | 0.0 | 0 | AssertionError:2 |
| B3 | 1/3 | 0.3333 | 1.0 | 0.0 | 0 | TypeError:2 |
| DISCARD | 2/3 | 0.6667 | 6.0 | 3.0 | 1 | AssertionError:1 |

Only the development split may be used for a pilot; held-out results belong to
the final R3 report.
