from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest

class TestCases(unittest.TestCase):

    def test_rng(self):
        mode1, numbers1 = task_func(random_seed=2)
        mode2, numbers2 = task_func(random_seed=2)
        self.assertEqual(mode1, mode2)
        self.assertCountEqual([_ for _ in numbers1], [_ for _ in numbers2])

    def test_case_1(self):
        mode, numbers = task_func(100, 1, 5, random_seed=1)
        self.assertEqual(mode, 4)
        expected = [(2, 18), (5, 22), (1, 20), (3, 14), (4, 26)]
        self.assertCountEqual([_ for _ in numbers], expected)

    def test_case_2(self):
        mode, numbers = task_func(50, 3, 7, random_seed=12)
        self.assertEqual(mode, 7)
        expected = [(6, 9), (5, 8), (7, 12), (4, 10), (3, 11)]
        self.assertCountEqual([_ for _ in numbers], expected)
