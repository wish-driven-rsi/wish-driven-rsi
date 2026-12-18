# Harness run

- Run: `r3-vertex-3p8flash`
- Tasks: 100
- Conditions: B1, H0, H1, H2, H3, H4, B2, B3, DISCARD
- Units: 2700/2700 (complete)
- Smoothed wishes: `293a4a8b2b53d792c9f219b7cbc7c8f388ad68e93264ad0db4575b7cfe9bc5ea`

| condition | passed | pass@1 | avg turns | avg questions | cap hits | buckets |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | 218/300 | 0.7267 | 5.61 | 0.0 | 48 | AssertionError:39, FileNotFoundError:1, LookupError:1, NonZeroExit:2, RuntimeError:7, Timeout:28, TypeError:1, ValueError:1, _UFuncNoLoopError:2 |
| H0 | 227/300 | 0.7567 | 4.97 | 0.0 | 21 | AssertionError:52, AttributeError:2, FileNotFoundError:4, NonZeroExit:7, RuntimeError:3, TypeError:3, ValueError:1, XMLSyntaxError:1 |
| H1 | 227/300 | 0.7567 | 6.0 | 0.0 | 17 | AssertionError:52, AttributeError:6, FileNotFoundError:4, ModuleNotFoundError:1, NonZeroExit:4, RuntimeError:2, Timeout:1, TypeError:3 |
| H2 | 229/300 | 0.7633 | 7.54 | 2.76 | 50 | AssertionError:49, AttributeError:3, NonZeroExit:2, RuntimeError:1, SyntaxError:1, Timeout:14, ValueError:1 |
| H3 | 242/300 | 0.8067 | 5.1 | 2.48 | 12 | AssertionError:56, ImportError:1, ValueError:1 |
| H4 | 222/300 | 0.74 | 5.34 | 0.0 | 31 | AssertionError:51, AttributeError:5, FileNotFoundError:6, ImportError:2, ModuleNotFoundError:1, NoSolution:1, NonZeroExit:3, RuntimeError:2, TypeError:2, ValueError:1, XMLSyntaxError:2, _UFuncNoLoopError:2 |
| B2 | 242/300 | 0.73 | 5.0 | 0.0 | 0 | AssertionError:45, AttributeError:1, FileNotFoundError:3, ImportError:1, NonZeroExit:2, SyntaxError:2, TypeError:3, XMLSyntaxError:1 |
| B3 | 150/300 | 0.5 | 1.0 | 0.0 | 0 | AssertionError:97, AttributeError:8, FileNotFoundError:7, ImportError:2, NameError:2, SyntaxError:9, TypeError:14, ValueError:9, ZeroDivisionError:2 |
| DISCARD | 222/300 | 0.74 | 7.09 | 2.48 | 43 | AssertionError:55, AttributeError:3, FileNotFoundError:5, ImportError:3, NameError:1, NonZeroExit:4, RuntimeError:1, TypeError:3, ValueError:2, XMLSyntaxError:1 |

Only the development split may be used for a pilot; held-out results belong to
the final R3 report.
