from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
class TestCases(unittest.TestCase):
    def test_small_range(self):
        self.assertEqual(task_func(2), [(1, 2)])
    def test_medium_range(self):
        expected_output = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
        self.assertEqual(task_func(4), expected_output)
    def test_large_range(self):
        result = task_func(10)
        self.assertEqual(len(result), 45)  # 10 choose 2 combinations
        self.assertIn((1, 10), result)
    def test_edge_case_empty(self):
        self.assertEqual(task_func(1), [])
    def test_invalid_input_negative(self):
        with self.assertRaises(ValueError):
            task_func(-1)
    def test_invalid_input_zero(self):
        with self.assertRaises(ValueError):
            task_func(0)
