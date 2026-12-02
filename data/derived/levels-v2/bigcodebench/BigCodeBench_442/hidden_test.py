from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import numpy as np
class TestCases(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        # Set up common matrices and tensors for testing
        self.TENSOR_SHAPE = (3, 3, 3)
        self.P = np.array([[6, 2, 7], [1, 1, 8], [8, 7, 1]])
        self.T = np.random.rand(*self.TENSOR_SHAPE)
        self.T_zeros = np.zeros(self.TENSOR_SHAPE)
        self.T_ones = np.ones(self.TENSOR_SHAPE)
    def test_case_1(self):
        # Test results and plot correctness
        pca_result, ax = task_func(self.P, self.T)
        self._common_assertions(pca_result, ax)
    def test_case_2(self):
        # Function should fail when input types are invalid
        with self.assertRaises(Exception):
            task_func("not a numpy array", self.T, self.TENSOR_SHAPE)
        with self.assertRaises(Exception):
            task_func(self.P, "not a numpy array", self.TENSOR_SHAPE)
        with self.assertRaises(Exception):
            task_func([], [], self.TENSOR_SHAPE)
    def test_case_3(self):
        # Function should fail when input shapes are invalid
        T_incorrect_shape = np.random.rand(2, 2, 2)
        with self.assertRaises(Exception):
            task_func(self.P, T_incorrect_shape, self.TENSOR_SHAPE)
        with self.assertRaises(Exception):
            task_func(np.array([]), np.array([]), self.TENSOR_SHAPE)
    def test_case_4(self):
        # Test custom shapes
        P = np.random.rand(5, 4)
        T = np.random.rand(5, 4, 4)
        pca_result, ax = task_func(P, T, tensor_shape=T.shape)
        self._common_assertions(pca_result, ax)
    def test_case_5(self):
        # Test with zeros
        pca_result, ax = task_func(self.P, self.T_zeros)
        self._common_assertions(pca_result, ax)
    def test_case_6(self):
        # Adjusting the matrix and tensor to have a slight variation
        P = np.array([[1.01, 0.01, 0.01], [0.01, 1.01, 0.01], [0.01, 0.01, 1.01]])
        T = np.ones(self.TENSOR_SHAPE) + 0.01 * np.random.rand(*self.TENSOR_SHAPE)
        pca_result, ax = task_func(P, T)
        # Assert that the PCA results don't produce NaN values and that there's a reduction in dimensionality
        self.assertFalse(np.isnan(pca_result).any())
        self.assertEqual(pca_result.shape[1], 2)
        # Also check common assertions
        self._common_assertions(pca_result, ax)
    def _common_assertions(self, pca_result, ax):
        # Common assertions for shape and plot labels
        self.assertEqual(pca_result.shape[1], 2)
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(ax.get_title(), "PCA Result Visualization")
        self.assertEqual(ax.get_xlabel(), "Principal Component 1")
        self.assertEqual(ax.get_ylabel(), "Principal Component 2")
    def tearDown(self):
        plt.close("all")
