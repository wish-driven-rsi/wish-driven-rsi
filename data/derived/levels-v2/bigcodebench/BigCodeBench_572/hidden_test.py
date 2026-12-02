from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from matplotlib.axes import Axes
class TestCases(unittest.TestCase):
    
    def test_case_1(self):
        ax = task_func(50)
        self.assertIsInstance(ax, Axes)
        self.assertEqual(len(ax.lines[0].get_ydata()), 50)
    def test_standard_functionality(self):
        """Test the function with default array length."""
        ax = task_func()
        self.assertIsInstance(ax, plt.Axes)
    def test_zero_length_array(self):
        """Test the function with zero array length."""
        ax = task_func(0)
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.lines[0].get_ydata()), 0)  # Expect no data points in the plot
    def test_non_default_length_array(self):
        """Test the function with non-default array lengths."""
        lengths = [50, 200]
        for length in lengths:
            ax = task_func(length)
            self.assertIsInstance(ax, plt.Axes)
            self.assertEqual(len(ax.lines[0].get_ydata()), length)
    def test_plot_output(self):
        """Verify the plot is generated and is of correct type."""
        ax = task_func()
        self.assertTrue(hasattr(ax, 'figure'), "Plot does not have associated figure attribute")
