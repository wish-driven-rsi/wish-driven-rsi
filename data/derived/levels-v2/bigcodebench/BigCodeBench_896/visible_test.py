from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from collections import Counter

class TestCases(unittest.TestCase):

    def test_length_one_count_ten(self):
        result = task_func(1, 10, seed=0)
        self.assertIsInstance(result, Counter)
        self.assertEqual(sum(result.values()), 10, 'The total count of letters should be 10.')

    def test_length_five_count_hundred(self):
        result = task_func(5, 100, seed=1)
        self.assertIsInstance(result, Counter)
        self.assertEqual(sum(result.values()), 500, 'The total count of letters should be 500.')

    def test_zero_length(self):
        result = task_func(0, 100, seed=2)
        self.assertIsInstance(result, Counter)
        self.assertEqual(sum(result.values()), 0, 'With length 0, there should be no letters.')
