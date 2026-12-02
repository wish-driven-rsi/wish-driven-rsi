from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd

class TestCases(unittest.TestCase):

    def test_case_1(self):
        result = task_func(['A', 'B', 'C', 'A', 'D', 'E', 'B', 'C'])
        expected = pd.DataFrame({'Category': ['A', 'B', 'C', 'A', 'D', 'E', 'B', 'C'], 'Encoded': [0, 1, 2, 0, 3, 4, 1, 2]})
        pd.testing.assert_frame_equal(result, expected)

    def test_case_2(self):
        result = task_func(['A', 'A', 'A'])
        expected = pd.DataFrame({'Category': ['A', 'A', 'A'], 'Encoded': [0, 0, 0]})
        pd.testing.assert_frame_equal(result, expected)

    def test_case_3(self):
        result = task_func([])
        expected = pd.DataFrame({'Category': [], 'Encoded': []})
        pd.testing.assert_frame_equal(result, expected, check_dtype=False)
