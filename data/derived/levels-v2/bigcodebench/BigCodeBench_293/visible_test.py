from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        ax, combs, sums = task_func((1, 2, 3, 4, 5, 6, 7, 8, 9, 10), 2)
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(combs), 45)
        self.assertEqual(len(sums), 45)

    def test_case_2(self):
        ax, combs, sums = task_func((2, 4, 6, 8, 10), 3)
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(combs), 10)
        self.assertEqual(len(sums), 10)

    def test_case_3(self):
        ax, combs, sums = task_func((), 0)
        self.assertIsInstance(ax, plt.Axes)
