from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import matplotlib.pyplot as plt
class TestCases(unittest.TestCase):
    def setUp(self):
        self.fig, self.ax = plt.subplots(subplot_kw={'polar': True})
    def test_positive_turns(self):
        """ Test the function with positive number of turns """
        num_turns = 3
        ax_modified = task_func(self.ax, num_turns)
        self.assertEqual(len(ax_modified.lines), 1)  # Checking if a spiral is plotted
        self.assertEqual(ax_modified.get_rlabel_position(), num_turns * 45)  # Radial label position
    def test_zero_turns(self):
        """ Test the function with zero turns """
        ax_modified = task_func(self.ax, 0)
        self.assertEqual(len(ax_modified.lines), 1)  # A line should still be plotted
    def test_negative_turns(self):
        """ Test the function with negative number of turns """
        ax_modified = task_func(self.ax, -3)
        self.assertEqual(len(ax_modified.lines), 1)  # A line should still be plotted
    def test_large_number_of_turns(self):
        """ Test the function with a large number of turns """
        ax_modified = task_func(self.ax, 100)
        self.assertEqual(len(ax_modified.lines), 1)  # A line should still be plotted
    def test_fractional_turns(self):
        """ Test the function with fractional number of turns """
        ax_modified = task_func(self.ax, 2.5)
        self.assertEqual(len(ax_modified.lines), 1)  # A line should still be plotted
