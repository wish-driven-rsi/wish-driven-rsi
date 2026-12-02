from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import string
import random
# Import the refined function
class TestCases(unittest.TestCase):
    def test_default_filename(self):
        # Test with default filename generation
        strings = [''.join(random.choice(string.ascii_uppercase + string.digits) for _ in range(10)) for _ in range(10)]
        loaded_strings = task_func(strings)
        self.assertEqual(strings, loaded_strings, "The loaded strings should match the input strings.")
    def test_custom_filename(self):
        # Test with a custom filename
        strings = [''.join(random.choice(string.ascii_uppercase + string.digits) for _ in range(5)) for _ in range(5)]
        filename = "custom_filename.pkl"
        loaded_strings = task_func(strings, filename)
        self.assertEqual(strings, loaded_strings, "The loaded strings should match the input strings.")
    def test_empty_list(self):
        # Test with an empty list of strings
        strings = []
        loaded_strings = task_func(strings)
        self.assertEqual(strings, loaded_strings, "The loaded strings should match the input strings.")
    def test_large_list(self):
        # Test with a large list of strings
        strings = [''.join(random.choice(string.ascii_uppercase + string.digits) for _ in range(100)) for _ in range(1000)]
        loaded_strings = task_func(strings)
        self.assertEqual(strings, loaded_strings, "The loaded strings should match the input strings.")
    def test_special_characters(self):
        # Test with strings containing special characters
        strings = [''.join(random.choice(string.ascii_uppercase + string.digits + string.punctuation) for _ in range(15)) for _ in range(15)]
        loaded_strings = task_func(strings)
        self.assertEqual(strings, loaded_strings, "The loaded strings should match the input strings.")
