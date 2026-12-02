from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import matplotlib.pyplot as plt

class TestCases(unittest.TestCase):

    def test_case_1(self):
        ax = task_func([[1, 2, 3], [4, 5, 6]])
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.get_xticklabels()), 8)
        self.assertEqual(len(ax.get_yticklabels()), 7)

    def test_case_2(self):
        ax = task_func([[1], [2], [3], [4], [5], [6]])
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.get_xticklabels()), 8)
        self.assertEqual(len(ax.get_yticklabels()), 7)

    def test_case_3(self):
        ax = task_func([[1, 1], [2, 2], [3, 3]])
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.get_xticklabels()), 11)
        self.assertEqual(len(ax.get_yticklabels()), 10)

    def tearDown(self):
        plt.close('all')
