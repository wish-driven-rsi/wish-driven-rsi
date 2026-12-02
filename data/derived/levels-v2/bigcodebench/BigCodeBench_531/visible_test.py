from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt

class TestCases(unittest.TestCase):

    def test_case_1(self):
        df = pd.DataFrame({'x': [1, 2, 2, 2, 3, 4], 'y': [1, 1, 1, 1, 3, 3]})
        duplicates, df_clustered, ax = task_func(df, random_state=42)
        self.assertEqual(duplicates, Counter({(2, 1): 3}))
        self.assertIn('cluster', df_clustered.columns)
        self.assertEqual(ax.get_title(), 'KMeans Clusters')
        self.assertFalse(df_clustered['cluster'].isna().any())

    def test_case_2(self):
        df = pd.DataFrame({'x': [1, 2, 3, 4, 5, 6], 'y': [1, 2, 3, 4, 5, 6]})
        duplicates, df_clustered, ax = task_func(df, random_state=42)
        self.assertEqual(duplicates, Counter())
        self.assertIn('cluster', df_clustered.columns)
        self.assertEqual(ax.get_title(), 'KMeans Clusters')

    def test_case_3(self):
        df = pd.DataFrame({'x': [1, 1, 1, 1, 1, 1], 'y': [1, 1, 1, 1, 1, 1]})
        duplicates, df_clustered, ax = task_func(df, random_state=42)
        self.assertEqual(duplicates, Counter({(1, 1): 6}))
        self.assertIn('cluster', df_clustered.columns)
        self.assertEqual(ax.get_title(), 'KMeans Clusters')

    def tearDown(self):
        plt.close('all')
