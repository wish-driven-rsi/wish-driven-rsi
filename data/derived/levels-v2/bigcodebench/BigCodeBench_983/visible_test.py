from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd

class TestCases(unittest.TestCase):

    def test_covariance_one(self):
        """Test basic case with expected covariance of 1.0"""
        df = pd.DataFrame({'A': [1, 2, 3], 'B': [4, 5, 6], 'C': [7, 8, 9]})
        covariance_df, _ = task_func(df)
        self.assertTrue((covariance_df == 1).all().all())

    def test_identical_values_dataframe(self):
        """Test DataFrame where all rows have identical values."""
        df = pd.DataFrame({'A': [1, 1, 1], 'B': [2, 2, 2]})
        covariance_df, _ = task_func(df)
        self.assertTrue((covariance_df == 0).all().all())

    def test_with_empty_dataframe(self):
        """Test handling empty input (should raise error)."""
        df = pd.DataFrame()
        with self.assertRaises(ValueError):
            task_func(df)
