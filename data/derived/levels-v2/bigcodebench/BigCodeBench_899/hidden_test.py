from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
class TestCases(unittest.TestCase):
    def setUp(self):
        random.seed(42)  # Setting seed for reproducibility
    def test_default_length(self):
        walk = task_func(seed=42)
        self.assertEqual(len(walk), 10001)  # Includes starting point
    def test_custom_length(self):
        walk = task_func(5000, seed=42)
        self.assertEqual(len(walk), 5001)  # Includes starting point
    def test_first_step_zero(self):
        walk = task_func(1, seed=42)
        self.assertEqual(walk[0], 0)  # First position should be 0
    def test_negative_length(self):
        with self.assertRaises(ValueError):
            task_func(-1)
    def test_output_type(self):
        walk = task_func(5, seed=42)
        self.assertEqual(walk.tolist(), [0, 1, 0, -1, -2, -1])
