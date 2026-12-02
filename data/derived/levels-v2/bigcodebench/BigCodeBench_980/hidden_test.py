from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
class TestCases(unittest.TestCase):
    def test_case_1(self):
        # Test basic case with integer values
        df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
        standardized_df, fig = task_func(df)
        self.assertTrue(np.allclose(standardized_df.mean(), 0))
        self.assertTrue(np.allclose(standardized_df.std(ddof=0), 1))
        self.assertTrue(isinstance(fig, plt.Figure))
    def test_case_2(self):
        # Test case with float values
        df = pd.DataFrame({"X": [1.1, 2.2, 3.3], "Y": [4.4, 5.5, 6.6]})
        standardized_df, fig = task_func(df)
        self.assertTrue(np.allclose(standardized_df.mean(), 0))
        self.assertTrue(np.allclose(standardized_df.std(ddof=0), 1))
        self.assertTrue(isinstance(fig, plt.Figure))
    def test_case_3(self):
        # Test case with negative values
        df = pd.DataFrame({"A": [-1, -2, -3], "B": [-4, -5, -6]})
        standardized_df, fig = task_func(df)
        self.assertTrue(np.allclose(standardized_df.mean(), 0))
        self.assertTrue(np.allclose(standardized_df.std(ddof=0), 1))
        self.assertTrue(isinstance(fig, plt.Figure))
    def test_case_4(self):
        # Test case with single column
        df = pd.DataFrame({"A": [1, 2, 3]})
        standardized_df, fig = task_func(df)
        self.assertTrue(np.allclose(standardized_df.mean(), 0))
        self.assertTrue(np.allclose(standardized_df.std(ddof=0), 1))
        self.assertTrue(isinstance(fig, plt.Figure))
    def test_case_5(self):
        # Test proper exception handling - no numeric columns
        df = pd.DataFrame({"A": ["apple", "banana", "cherry"]})
        with self.assertRaises(ValueError):
            task_func(df)
    def test_case_6(self):
        # Test proper exception handling - empty dataframe
        df = pd.DataFrame()
        with self.assertRaises(ValueError):
            task_func(df)
    def test_case_7(self):
        # Test ignoring non-numeric columns
        df = pd.DataFrame({"A": [1, 2, 3], "B": ["x", "y", "z"], "C": [4.5, 5.5, 6.5]})
        standardized_df, fig = task_func(df)
        self.assertTrue("B" in standardized_df.columns)
        self.assertTrue(np.allclose(standardized_df[["A", "C"]].mean(), 0))
        self.assertTrue(np.allclose(standardized_df[["A", "C"]].std(ddof=0), 1))
        self.assertIsInstance(fig, plt.Figure)
