from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import numpy as np
import matplotlib.pyplot as plt
class TestCases(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        self.array = np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
        self.expected_labels = ["1", "2", "3", "4", "5"]
    def test_default_features(self):
        """Test heatmap with default features."""
        ax = task_func(self.array)
        xticklabels = [tick.get_text() for tick in ax.get_xticklabels()]
        self.assertEqual(xticklabels, self.expected_labels)
        self.assertTrue(len(ax.collections), 1)
    def test_custom_features(self):
        """Test heatmap with custom features."""
        custom_labels = ["A", "B", "C", "D", "E"]
        ax = task_func(self.array, features=custom_labels)
        xticklabels = [tick.get_text() for tick in ax.get_xticklabels()]
        self.assertEqual(xticklabels, custom_labels)
        self.assertTrue(len(ax.collections), 1)
    def test_features_mismatch(self):
        """Test for error when features list does not match array dimensions."""
        with self.assertRaises(ValueError):
            task_func(self.array, features=["A", "B"])
    def test_seed_reproducibility(self):
        """Test if seeding makes shuffling reproducible."""
        ax1 = task_func(self.array, seed=42)
        ax2 = task_func(self.array, seed=42)
        heatmap_data1 = ax1.collections[0].get_array().data
        heatmap_data2 = ax2.collections[0].get_array().data
        np.testing.assert_array_equal(heatmap_data1, heatmap_data2)
    def test_empty_array(self):
        """Test for handling an empty array."""
        with self.assertRaises(ValueError):
            task_func(np.array([]))
    def tearDown(self):
        """Cleanup plot figures after each test."""
        plt.close("all")
