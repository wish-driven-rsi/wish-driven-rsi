from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from unittest.mock import patch
import numpy as np
import statistics

class TestCases(unittest.TestCase):

    def test_return_types(self):
        """Ensure the function returns a numpy.ndarray and an integer."""
        data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        result = task_func(data, 5)
        self.assertIsInstance(result[0], np.ndarray, 'First return value should be an ndarray')
        self.assertIsInstance(result[1], int, 'Second return value should be an int')

    def test_greater_than_average(self):
        """Verify the returned array contains only values greater than the average of the data list."""
        data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        result = task_func(data, 5)
        self.assertTrue(all((val > statistics.mean(data) for val in result[0])), "All returned values should be greater than the data's average")

    def test_count_greater_than_value(self):
        """Check if the function correctly counts the number of values greater than the specified value."""
        data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        _, count = task_func(data, 5)
        self.assertEqual(count, 5, 'The count of values greater than 5 should be 5')
