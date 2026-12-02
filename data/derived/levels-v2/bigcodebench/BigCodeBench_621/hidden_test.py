from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
class TestCases(unittest.TestCase):
    def test_case_1(self):
        ax = task_func([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.lines[0].get_ydata()), 9)
    def test_case_2(self):
        ax = task_func([[-1, -2, -3], [-4, -5, -6], [-7, -8, -9]])
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.lines[0].get_ydata()), 9)
    def test_case_3(self):
        ax = task_func([[1, -2, 3], [-4, 5, -6], [7, -8, 9]])
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.lines[0].get_ydata()), 9)
    def test_case_4(self):
        ax = task_func([[1, 2, 3, 4, 5]])
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.lines[0].get_ydata()), 5)
    def test_case_5(self):
        ax = task_func([[1, 2], [3, 4, 5, 6], [7]])
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.lines[0].get_ydata()), 7)
