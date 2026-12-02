from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import matplotlib.pyplot as plt
import numpy as np

class TestCases(unittest.TestCase):

    def _test_plot(self, ax):
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(ax.get_xlabel(), 'Date')
        self.assertEqual(ax.get_ylabel(), 'Temperature (°C)')
        self.assertEqual(ax.get_title(), 'Temperature Trend')

    def test_case_1(self):
        ax = task_func()
        self._test_plot(ax)

    def test_case_2(self):
        for n_days in [1, 5, 50, 100]:
            ax = task_func(n_days, random_seed=2)
            self._test_plot(ax)
            self.assertEqual(len(ax.lines[0].get_ydata()), n_days)

    def test_case_3(self):
        with self.assertRaises(Exception):
            task_func(0, random_seed=4)

    def tearDown(self):
        plt.close('all')
