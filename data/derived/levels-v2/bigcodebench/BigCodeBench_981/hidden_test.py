from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd
import matplotlib
import warnings
class TestCases(unittest.TestCase):
    def test_valid_input(self):
        """Tests correct DataFrame structure and plot type with valid inputs."""
        df, ax = task_func("2022-01-01", "2022-01-10", 2, seed=42)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(df.shape[1], 2)
        self.assertEqual(len(df.index), 10)
        self.assertIsInstance(ax, matplotlib.axes._axes.Axes)
        self.assertTrue((df <= 100).all().all() and (df >= 0).all().all())
    def test_seed_reproducibility(self):
        """Tests if providing a seed results in reproducible outputs."""
        df1, _ = task_func("2022-01-01", "2022-01-05", 1, seed=42)
        df2, _ = task_func("2022-01-01", "2022-01-05", 1, seed=42)
        pd.testing.assert_frame_equal(df1, df2)
        self.assertTrue((df1 <= 100).all().all() and (df1 >= 0).all().all())
    def test_negative_num_series(self):
        """Tests if function raises an error when num_series is less than 1."""
        with self.assertRaises(ValueError):
            task_func("2022-01-01", "2022-01-10", 0)
    def test_start_date_after_end_date(self):
        """Tests if function raises an error when start date is after end date."""
        with self.assertRaises(ValueError):
            task_func("2022-01-10", "2022-01-01", 1)
    def test_single_day_series(self):
        """Tests DataFrame structure and plot type when start and end dates are the same."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            df, ax = task_func("2022-07-01", "2022-07-01", 1, seed=42)
        self.assertEqual(len(df.index), 1)
        self.assertIsInstance(ax, matplotlib.axes._axes.Axes)
        self.assertTrue((df <= 100).all().all() and (df >= 0).all().all())
    def test_multiple_series_names(self):
        """Tests if the generated DataFrame contains correct series names."""
        df, _ = task_func("2022-01-01", "2022-01-05", 3, seed=42)
        expected_columns = ["series_1", "series_2", "series_3"]
        self.assertListEqual(list(df.columns), expected_columns)
        self.assertTrue((df <= 100).all().all() and (df >= 0).all().all())
    def test_plot_attributes(self):
        """Tests the attributes of the plot, including title, x-label, and y-label."""
        _, ax = task_func("2022-01-01", "2022-01-05", 2, seed=42)
        self.assertEqual(ax.get_title(), "Random Time Series")
        self.assertEqual(ax.get_xlabel(), "Date")
        self.assertEqual(ax.get_ylabel(), "Value")
        self.assertTrue(len(ax.lines) == 2)
