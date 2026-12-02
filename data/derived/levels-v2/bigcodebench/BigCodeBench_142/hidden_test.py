from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import numpy as np
import matplotlib.pyplot as plt
class TestCases(unittest.TestCase):
    def setUp(self):
        self.fig, self.axs = task_func()
    def test_return_types(self):
        self.assertIsInstance(self.fig, plt.Figure)
        self.assertEqual(len(self.axs), 2)
        for ax in self.axs:
            self.assertIsInstance(ax, plt.Axes)
    def test_plot_titles(self):
        self.assertEqual(self.axs[0].get_title(), 'Sine function')
        self.assertEqual(self.axs[1].get_title(), 'Cosine function')
    def test_axes_labels(self):
        self.assertEqual(self.axs[0].get_xlabel(), 'x')
        self.assertEqual(self.axs[0].get_ylabel(), 'sin(x)')
        self.assertEqual(self.axs[1].get_xlabel(), 'x')
        self.assertEqual(self.axs[1].get_ylabel(), 'cos(x)')
    def test_plot_contents(self):
        sine_line = self.axs[0].lines[0]
        cosine_line = self.axs[1].lines[0]
        np.testing.assert_array_almost_equal(sine_line.get_ydata(), np.sin(sine_line.get_xdata()), decimal=5)
        np.testing.assert_array_almost_equal(cosine_line.get_ydata(), np.cos(cosine_line.get_xdata()), decimal=5)
    def test_x_values_range(self):
        for ax in self.axs:
            line = ax.lines[0]
            self.assertTrue(np.all(line.get_xdata() >= 0) and np.all(line.get_xdata() <= 2 * np.pi))
