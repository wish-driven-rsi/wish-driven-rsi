from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd
import numpy as np
from datetime import datetime

class TestCases(unittest.TestCase):

    def setUp(self):
        self.default_days = [datetime(2024, 1, 1) + timedelta(days=x) for x in range(7)]

    def test_default_days_range(self):
        """Test the default days range is correctly applied."""
        initial_df = pd.DataFrame()
        report_df, _ = task_func(initial_df, seed=42)
        unique_days = sorted(report_df['Day'].dt.date.unique())
        expected_days = [day.date() for day in self.default_days]
        self.assertEqual(len(unique_days), len(expected_days), 'The number of unique days should match the default range.')
        for day in unique_days:
            self.assertIn(day, expected_days, 'Each unique day should be within the default range.')

    def test_custom_days_range(self):
        """Test functionality with a custom days range."""
        initial_df = pd.DataFrame()
        custom_days = [datetime(2024, 1, 10), datetime(2024, 1, 11)]
        report_df, _ = task_func(initial_df, days=custom_days, seed=42)
        unique_days = sorted(report_df['Day'].dt.date.unique())
        expected_custom_days = [day.date() for day in custom_days]
        self.assertEqual(len(unique_days), len(expected_custom_days), 'The number of unique days should match the custom range.')
        for day in unique_days:
            self.assertIn(day, expected_custom_days, 'Each unique day should be within the custom range.')

    def test_sales_bounds(self):
        """Test custom sales bounds are respected."""
        initial_df = pd.DataFrame()
        report_df, _ = task_func(initial_df, seed=42, sales_lower_bound=20, sales_upper_bound=30)
        sales_values = report_df['Sales'].unique()
        self.assertTrue(all((20 <= val < 30 for val in sales_values)), 'All sales values should be within the specified bounds.')
