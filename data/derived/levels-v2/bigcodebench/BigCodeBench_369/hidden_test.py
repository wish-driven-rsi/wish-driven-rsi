from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
class TestCases(unittest.TestCase):
    def test_case_1(self):
        l1 = np.array([1, 2, 2, 3, 3, 3, 4, 4, 4, 4])
        ax1 = task_func(l1)
        mu, std = stats.norm.fit(l1)
        expected_title_1 = f"Fit results: mu = {mu:.2f},  std = {std:.2f}"
        self.assertIsInstance(ax1, plt.Axes, "Return type should be a matplotlib Axes object.")
        self.assertEqual(ax1.get_title(), expected_title_1, "Incorrect title for test case 1.")
    
    def test_case_2(self):
        l2 = np.array([5, 5, 5, 5, 5])
        ax2 = task_func(l2)
        self.assertIsInstance(ax2, plt.Axes, "Return type should be a matplotlib Axes object.")
        self.assertEqual(ax2.get_title(), "Fit results: mu = 5.00,  std = 0.00", "Incorrect title for test case 2.")
    def test_case_3(self):
        l3 = np.array([1, 2, 3, 4, 5, 6, 6, 7, 8, 8, 9])
        ax3 = task_func(l3)
        mu, std = stats.norm.fit(l3)
        expected_title_3 = f"Fit results: mu = {mu:.2f},  std = {std:.2f}"
        self.assertIsInstance(ax3, plt.Axes, "Return type should be a matplotlib Axes object.")
        self.assertEqual(ax3.get_title(), expected_title_3, "Incorrect title for test case 3.")
    
    def test_case_4(self):
        l4 = np.array([10, 10, 10, 10, 10])
        ax4 = task_func(l4)
        self.assertIsInstance(ax4, plt.Axes, "Return type should be a matplotlib Axes object.")
        self.assertEqual(ax4.get_title(), "Fit results: mu = 10.00,  std = 0.00", "Incorrect title for test case 4.")
        
    def test_case_5(self):
        l5 = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
        ax5 = task_func(l5)
        mu, std = stats.norm.fit(l5)
        expected_title_5 = f"Fit results: mu = {mu:.2f},  std = {std:.2f}"
        self.assertIsInstance(ax5, plt.Axes, "Return type should be a matplotlib Axes object.")
        self.assertEqual(ax5.get_title(), expected_title_5, "Incorrect title for test case 5.")
