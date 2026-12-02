from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import math

class TestCases(unittest.TestCase):

    def test_return_type(self):
        """Test that the function returns a dictionary."""
        result = task_func([3, 4, 5])
        self.assertIsInstance(result, dict)

    def test_empty_list(self):
        """Test function with an empty list."""
        result = task_func([])
        self.assertEqual(result, {})

    def test_single_element(self):
        """Test function with a single-element list."""
        result = task_func([5])
        self.assertEqual(result, {5: 120})
