from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import numpy.testing as npt

class TestCases(unittest.TestCase):

    def setUp(self):
        self.x = [np.array([1, 2, 3]), np.array([4, 5, 6])]
        self.y = [np.array([4, 5, 6]), np.array([7, 8, 9])]
        self.labels = ['Group 1', 'Group 2']

    def test_figure_type(self):
        """Test that the function returns a matplotlib figure."""
        fig = task_func(self.x, self.y, self.labels)
        self.assertTrue(str(type(fig)).endswith("matplotlib.figure.Figure'>"))

    def test_plot_labels(self):
        """Test that the correct number of labels are in the legend."""
        fig = task_func(self.x, self.y, self.labels)
        ax = fig.axes[0]
        self.assertEqual(len(ax.get_legend_handles_labels()[1]), len(self.labels))

    def test_non_empty_plot(self):
        """Test that the plot is not empty."""
        fig = task_func(self.x, self.y, self.labels)
        ax = fig.axes[0]
        self.assertTrue(len(ax.lines) > 0)
