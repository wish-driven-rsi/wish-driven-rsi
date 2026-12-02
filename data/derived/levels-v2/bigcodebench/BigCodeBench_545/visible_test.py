from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest

class TestCases(unittest.TestCase):

    def test_default_functionality(self):
        """Test the function with default parameters."""
        result = task_func()
        self.assertIsInstance(result, bytes)

    def test_custom_hex_keys(self):
        """Test the function with a custom list of hexadecimal keys."""
        custom_keys = ['1A2FC614', '1B0FC614', '1C9FC614']
        result = task_func(hex_keys=custom_keys)
        self.assertIsInstance(result, bytes)

    def test_empty_list(self):
        """Test the function with an empty list."""
        with self.assertRaises(IndexError):
            task_func(hex_keys=[])
