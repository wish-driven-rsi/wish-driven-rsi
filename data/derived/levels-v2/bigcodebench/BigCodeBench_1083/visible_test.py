from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd
from matplotlib.axes import Axes
import matplotlib.pyplot as plt

class TestCases(unittest.TestCase):
    """Test cases for task_func."""

    def test_valid_data(self):
        """Test with valid data."""
        data = {'Salary_String': ['1,000', '2,000', '3,000'], 'Experience': [1, 2, 3]}
        result = task_func(data)
        self.assertIsInstance(result, Axes)

    def test_missing_key(self):
        """Test with missing key in input dictionary."""
        data = {'Salary_String': ['1,000', '2,000', '3,000']}
        with self.assertRaises(ValueError):
            task_func(data)

    def test_empty_data(self):
        """Test with empty data."""
        data = {'Salary_String': [], 'Experience': []}
        result = task_func(data)
        self.assertIsInstance(result, Axes)

    def tearDown(self):
        plt.close('all')
