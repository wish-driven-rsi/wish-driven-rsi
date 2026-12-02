from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import numpy as np

class TestCases(unittest.TestCase):

    def test_regular_input(self):
        data_list = [('a', 1, 2), ('b', 2, 3), ('c', 3, 4), ('d', 4, 5), ('e', 5, 6)]
        expected_result = [np.nan, 3.0, 4.0]
        result = task_func(data_list)
        np.testing.assert_almost_equal(result, expected_result)

    def test_non_numeric_values(self):
        data_list = [('a', 'x', 2), ('b', 2, 3), ('c', 'y', 4), ('d', 4, 'z'), ('e', 'k', 6)]
        expected_result = [np.nan, 3.0, 3.75]
        result = task_func(data_list)
        np.testing.assert_equal(result, expected_result)

    def test_uneven_tuples(self):
        data_list = [('a', 1), ('b', 2, 3), ('c',), ('d', 4, 5, 6), ('e', 5, 6)]
        expected_result = [np.nan, 3.0, 4.66666666, 6.0]
        result = task_func(data_list)
        np.testing.assert_almost_equal(result, expected_result)
