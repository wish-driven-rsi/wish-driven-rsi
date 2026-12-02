from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
class TestCases(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
    def test_data_correctness(self):
        """Tests if the normal distribution parameters accurately represent the data's distribution."""
        mean, std_dev = 0, 1
        df = pd.DataFrame({"F": np.random.normal(mean, std_dev, 5000)})
        ax = task_func(df, "F")
        line = ax.lines[
            0
        ]  # Assuming the normal distribution line is the first line object in the plot
        x_data = line.get_xdata()
        y_data = line.get_ydata()
        # The peak of the normal distribution curve should be at the mean
        estimated_mean = x_data[np.argmax(y_data)]
        self.assertAlmostEqual(
            estimated_mean,
            mean,
            places=1,
            msg="The calculated mean does not match the expected mean.",
        )
    def test_bins_parameter(self):
        """Verifies that changing the number of bins affects the plot."""
        df = pd.DataFrame({"B": np.random.normal(0, 1, 100)})
        ax_default_bins = task_func(df, "B")
        ax_more_bins = task_func(df, "B", bins=50)
        self.assertNotEqual(
            ax_default_bins.patches,
            ax_more_bins.patches,
            "Different 'bins' parameters should result in different histograms.",
        )
    def test_alpha_parameter(self):
        """Checks if the alpha parameter correctly sets the transparency."""
        df = pd.DataFrame({"C": np.random.normal(0, 1, 100)})
        ax = task_func(df, "C", alpha=0.1)
        self.assertLess(
            ax.patches[0].get_alpha(),
            0.5,
            "The alpha parameter should control the transparency of histogram bars.",
        )
    def test_density_parameter(self):
        """Ensures the density parameter properly normalizes the histogram."""
        df = pd.DataFrame({"D": np.random.normal(0, 1, 100)})
        ax = task_func(df, "D", density=False)
        total_bar_area = sum((p.get_width() * p.get_height() for p in ax.patches))
        self.assertNotEqual(
            total_bar_area,
            1,
            "With 'density=False', the histogram should not be normalized to form a probability density.",
        )
    def test_color_parameter(self):
        """Validates that the histogram bars use the specified color."""
        df = pd.DataFrame({"E": np.random.normal(0, 1, 100)})
        ax = task_func(
            df, "E", color="blue", alpha=0.6
        )  # Match alpha value with the function's default or specified value
        for patch in ax.patches:
            self.assertEqual(
                patch.get_facecolor(),
                colors.to_rgba("blue", alpha=0.6),
                "The bars should match the specified color.",
            )
    def tearDown(self):
        plt.close("all")
