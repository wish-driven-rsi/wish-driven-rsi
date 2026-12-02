from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd
import matplotlib.pyplot as plt
class TestCases(unittest.TestCase):
    def test_value_replacement(self):
        df = pd.DataFrame({
            'feature1': [1, 2, 3],
            'feature2': [4, 5, 6],
            'feature3': [7, 8, 9],
            'feature4': [10, 11, 12],
            'feature5': [13, 14, 15],
            'target': [0, 1, 1]
        })
        dict_mapping = {1: 11, 0: 22}
        result_df, _ = task_func(df, dict_mapping)
        self.assertTrue(11 in result_df.values)
        self.assertTrue(22 in result_df.values)
    def test_feature_standardization(self):
        df = pd.DataFrame({
            'feature1': [1, 2, 3],
            'feature2': [4, 5, 6],
            'feature3': [7, 8, 9],
            'feature4': [10, 11, 12],
            'feature5': [13, 14, 15],
            'target': [0, 1, 1]
        })
        result_df, _ = task_func(df, {})
        for feature in ['feature1', 'feature2', 'feature3', 'feature4', 'feature5']:
            self.assertAlmostEqual(result_df[feature].mean(), 0, places=1)
            self.assertAlmostEqual(int(result_df[feature].std()), 1, places=1)
    def test_no_histogram_plotting(self):
        df = pd.DataFrame({
            'feature1': [1, 2, 3],
            'feature2': [4, 5, 6],
            'feature3': [7, 8, 9],
            'feature4': [10, 11, 12],
            'feature5': [13, 14, 15],
            'target': [0, 1, 1]
        })
        result, _ = task_func(df, {}, plot_histogram=False)
        self.assertIsInstance(result, pd.DataFrame)
    def test_missing_features_handling(self):
        df = pd.DataFrame({
            'feature1': [1, 2, 3],
            'target': [0, 1, 1]
        })
        with self.assertRaises(ValueError):
            task_func(df, {})
    def test_histogram_plotting(self):
        df = pd.DataFrame({
            'feature1': [1, 2, 3],
            'feature2': [4, 5, 6],
            'feature3': [7, 8, 9],
            'feature4': [10, 11, 12],
            'feature5': [13, 14, 15],
            'target': [0, 1, 1]
        })
        result_df, ax = task_func(df, {}, plot_histogram=True)
        self.assertTrue(hasattr(ax, 'hist'))
        self.assertIsInstance(ax, plt.Axes)
        plt.close()
    
    def test_non_df(self):
        with self.assertRaises(ValueError):
            task_func("non_df", {})
