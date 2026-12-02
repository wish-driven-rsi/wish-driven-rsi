from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import matplotlib.pyplot as plt
class TestCases(unittest.TestCase):
    def test_case_1(self):
        # Test non-overlapping numbers split into multi-item listss
        ax = task_func([[1, 2, 3], [4, 5, 6]])
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.get_xticklabels()), 8)
        self.assertEqual(len(ax.get_yticklabels()), 7)
    def test_case_2(self):
        # Test non-overlapping numbers in individual lists
        ax = task_func([[1], [2], [3], [4], [5], [6]])
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.get_xticklabels()), 8)
        self.assertEqual(len(ax.get_yticklabels()), 7)
    def test_case_3(self):
        # Test overlapping numbers split into multi-item lists
        ax = task_func([[1, 1], [2, 2], [3, 3]])
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.get_xticklabels()), 11)
        self.assertEqual(len(ax.get_yticklabels()), 10)
    def test_case_4(self):
        # Test overlapping numbers that repeat across items
        ax = task_func([[1, 2], [1, 3], [2, 3]])
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.get_xticklabels()), 11)
        self.assertEqual(len(ax.get_yticklabels()), 10)
    def test_case_5(self):
        # Test overlapping numbers in individual lists
        ax = task_func([[1], [1], [2], [2], [3], [3]])
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.get_xticklabels()), 11)
        self.assertEqual(len(ax.get_yticklabels()), 10)
        
    def test_case_6(self):
        # Test case with uneven segment sizes
        ax = task_func([[10, 20, 30], [40]])
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.get_xticklabels()), 9)
        self.assertEqual(len(ax.get_yticklabels()), 7)
    def test_case_7(self):
        # Test negative integers
        ax = task_func([[-1, -2], [-2, -3]])
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.get_xticklabels()), 11)
        self.assertEqual(len(ax.get_yticklabels()), 10)
    def test_case_8(self):
        # Test larger integers
        ax = task_func([[10000, 20000], [30000]])
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.get_xticklabels()), 11)
        self.assertEqual(len(ax.get_yticklabels()), 7)
    def test_case_9(self):
        # Test single element
        ax = task_func([[1]])
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.get_xticklabels()), 11)
        self.assertEqual(len(ax.get_yticklabels()), 7)
    def test_case_10(self):
        # Test handling mix of valid sublists and empty ones
        ax = task_func([[], [1, 2], [], [3, 4], []])
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.get_xticklabels()), 9)
        self.assertEqual(len(ax.get_yticklabels()), 7)
    def test_case_11(self):
        # Test handling NumPy array conversion
        ax = task_func([[np.int64(1)], [np.int32(2)], [3]])
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.get_xticklabels()), 11)
        self.assertEqual(len(ax.get_yticklabels()), 7)
    def test_case_12(self):
        # Test handling invalid input - fully empty lists, excessive nesting
        with self.assertRaises(ValueError):
            task_func([[], [], []])
        with self.assertRaises(ValueError):
            task_func([[[1]], [2], [3]])
    def test_case_13(self):
        # Test handling invalid input - non-int types
        with self.assertRaises(TypeError):
            task_func([1.1, 2.2], [3.3])
        with self.assertRaises(TypeError):
            task_func(["1", "2"], ["3", "4"])
        with self.assertRaises(TypeError):
            task_func([[1, 2], ["a", "b"]])
    def tearDown(self):
        plt.close("all")
