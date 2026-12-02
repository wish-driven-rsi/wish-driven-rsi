from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest

class TestCases(unittest.TestCase):

    def setUp(self):
        random.seed(42)

    def test_default_length(self):
        walk = task_func(seed=42)
        self.assertEqual(len(walk), 10001)

    def test_custom_length(self):
        walk = task_func(5000, seed=42)
        self.assertEqual(len(walk), 5001)

    def test_first_step_zero(self):
        walk = task_func(1, seed=42)
        self.assertEqual(walk[0], 0)
