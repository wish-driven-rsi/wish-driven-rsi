from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import numpy as np

class TestCases(unittest.TestCase):

    def setUp(self):
        self.array2x5 = np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
        self.array5x1 = np.array([[1], [2], [3], [4], [5]])

    def test_with_empty_array(self):
        """Test handling of an empty array."""
        array = np.empty((0, 0))
        df = task_func(array, seed=42)
        self.assertTrue(df.empty, 'The returned DataFrame should be empty.')
        self.assertTrue((df.columns == ['PC1', 'PC2']).all(), "Column names should be 'PC1' and 'PC2' even for an empty DataFrame.")

    def test_with_2x5_array(self):
        """Test PCA on a 2x5 array with shuffled columns."""
        df = task_func(self.array2x5, seed=42)
        self.assertEqual(df.shape, (2, 2), 'DataFrame shape should be (2, 2).')
        self.assertTrue((df.columns == ['PC1', 'PC2']).all(), "Column names should be 'PC1' and 'PC2'.")

    def test_with_5x1_array(self):
        """Test PCA on a 5x1 array."""
        df = task_func(self.array5x1, seed=0)
        self.assertEqual(df.shape, (5, 1), 'DataFrame shape should be (5, 1) for a single component.')
        self.assertTrue((df.columns == ['PC1']).all(), "Column name should be 'PC1' for a single component.")
