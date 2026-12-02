from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import pandas as pd
import numpy as np
import unittest
import os
from sklearn.datasets import make_blobs

class TestCases(unittest.TestCase):
    """Tests for task_func."""

    def setUp(self) -> None:
        os.environ['LOKY_MAX_CPU_COUNT'] = '2'

    def test_random_data_size_100(self):
        """Test with random data of size 100 and default number of clusters"""
        np.random.seed(42)
        s1 = pd.Series(np.random.rand(100), name='feature1')
        np.random.seed(0)
        s2 = pd.Series(np.random.rand(100), name='feature2')
        labels, ax = task_func(s1, s2)
        self.assertIsInstance(labels, np.ndarray)
        self.assertEqual(ax.get_title(), 'K-Means Clustering')

    def test_random_data_custom_clusters(self):
        """Test with random data of size 100 and custom number of clusters"""
        np.random.seed(42)
        s1 = pd.Series(np.random.rand(100), name='feature1')
        np.random.seed(0)
        s2 = pd.Series(np.random.rand(100), name='feature2')
        labels, ax = task_func(s1, s2, n_clusters=5)
        self.assertIsInstance(labels, np.ndarray)
        self.assertEqual(len(set(labels)), 5)
        self.assertEqual(ax.get_title(), 'K-Means Clustering')

    def test_invalid_input_non_series(self):
        """Test with invalid input types (non-Series)"""
        with self.assertRaises(ValueError):
            task_func([1, 2, 3], pd.Series([4, 5, 6]))

    def tearDown(self):
        plt.clf()
