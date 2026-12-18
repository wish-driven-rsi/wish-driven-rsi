# Harness run

- Run: `r3-vertex-3p7flash`
- Tasks: 100
- Conditions: B1, H0, H1, H2, H3, H4, B2, B3, DISCARD
- Units: 2170/2700 (partial)
- Smoothed wishes: `293a4a8b2b53d792c9f219b7cbc7c8f388ad68e93264ad0db4575b7cfe9bc5ea`

| condition | passed | pass@1 | avg turns | avg questions | cap hits | buckets |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | 232/300 | 0.7733 | 4.38 | 0.0 | 23 | AssertionError:42, AttributeError:1, ModuleNotFoundError:1, Timeout:23, _UFuncNoLoopError:1 |
| H0 | 229/300 | 0.7633 | 3.87 | 0.0 | 1 | AssertionError:57, AttributeError:3, FileNotFoundError:3, NonZeroExit:2, TypeError:3, ValueError:1, XMLSyntaxError:1, ZeroDivisionError:1 |
| H1 | 232/300 | 0.7733 | 4.53 | 0.0 | 2 | AssertionError:56, AttributeError:2, FileNotFoundError:3, NonZeroExit:2, TypeError:3, ValueError:1, XMLSyntaxError:1 |
| H2 | 251/300 | 0.8367 | 5.46 | 1.88 | 1 | AssertionError:48, RuntimeError:1 |
| H3 | 240/300 | 0.8 | 3.76 | 2.48 | 0 | AssertionError:60 |
| H4 | 228/300 | 0.76 | 3.95 | 0.0 | 2 | AssertionError:57, AttributeError:1, FileNotFoundError:3, NonZeroExit:1, TypeError:6, ValueError:2, XMLSyntaxError:2 |
| B2 | 246/300 | 0.7567 | 5.0 | 0.0 | 0 | AssertionError:46, AttributeError:1, FileNotFoundError:1, NonZeroExit:2, TypeError:3, XMLSyntaxError:1 |
| B3 | 22/70 | 0.3143 | 1.0 | 0.0 | 0 | AssertionError:35, AttributeError:3, OSError:1, TypeError:8, ValueError:1 |
| DISCARD | 0/0 | None | None | None | 0 | — |

Only the development split may be used for a pilot; held-out results belong to
the final R3 report.
