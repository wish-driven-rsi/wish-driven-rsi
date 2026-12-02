from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import numpy as np
import matplotlib.pyplot as plt
class TestCases(unittest.TestCase):
    def test_case_1(self):
        # Input 1: simple 2D array
        l = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
        ax = task_func(l)
        self.assertTrue(isinstance(ax, plt.Axes))
        self.assertEqual(ax.get_title(), "PCA Result")
        self.assertEqual(ax.get_xlabel(), "First Principal Component")
        self.assertEqual(ax.get_ylabel(), "Second Principal Component")
        # Check the number of points
        self.assertEqual(len(ax.collections[0].get_offsets()), len(l))
        plt.close()
    def test_case_2(self):
        # Input 2: another simple 2D array
        l = np.array([[2, 3], [4, 5], [6, 7], [8, 9]])
        ax = task_func(l)
        self.assertTrue(isinstance(ax, plt.Axes))
        self.assertEqual(ax.get_title(), "PCA Result")
        self.assertEqual(ax.get_xlabel(), "First Principal Component")
        self.assertEqual(ax.get_ylabel(), "Second Principal Component")
        # Check the number of points
        self.assertEqual(len(ax.collections[0].get_offsets()), len(l))
        plt.close()
    def test_case_3(self):
        # Input 3: larger array
        np.random.seed(0)
        l = np.random.rand(10, 2)
        ax = task_func(l)
        self.assertTrue(isinstance(ax, plt.Axes))
        self.assertEqual(ax.get_title(), "PCA Result")
        self.assertEqual(ax.get_xlabel(), "First Principal Component")
        self.assertEqual(ax.get_ylabel(), "Second Principal Component")
        # Check the number of points
        self.assertEqual(len(ax.collections[0].get_offsets()), len(l))
        plt.close()
    def test_case_4(self):
        # Input 4: array with similar values (less variance)
        l = np.array([[1, 2], [1, 2.1], [1.1, 2], [1.1, 2.1]])
        ax = task_func(l)
        self.assertTrue(isinstance(ax, plt.Axes))
        self.assertEqual(ax.get_title(), "PCA Result")
        self.assertEqual(ax.get_xlabel(), "First Principal Component")
        self.assertEqual(ax.get_ylabel(), "Second Principal Component")
        # Check the number of points
        self.assertEqual(len(ax.collections[0].get_offsets()), len(l))
        plt.close()
    def test_case_5(self):
        # Input 5: array with larger values
        l = np.array([[100, 200], [300, 400], [500, 600], [700, 800]])
        ax = task_func(l)
        self.assertTrue(isinstance(ax, plt.Axes))
        self.assertEqual(ax.get_title(), "PCA Result")
        self.assertEqual(ax.get_xlabel(), "First Principal Component")
        self.assertEqual(ax.get_ylabel(), "Second Principal Component")
        # Check the number of points
        self.assertEqual(len(ax.collections[0].get_offsets()), len(l))
        plt.close()
