from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import string
import random

class TestCases(unittest.TestCase):

    def test_default_filename(self):
        strings = [''.join((random.choice(string.ascii_uppercase + string.digits) for _ in range(10))) for _ in range(10)]
        loaded_strings = task_func(strings)
        self.assertEqual(strings, loaded_strings, 'The loaded strings should match the input strings.')

    def test_custom_filename(self):
        strings = [''.join((random.choice(string.ascii_uppercase + string.digits) for _ in range(5))) for _ in range(5)]
        filename = 'custom_filename.pkl'
        loaded_strings = task_func(strings, filename)
        self.assertEqual(strings, loaded_strings, 'The loaded strings should match the input strings.')

    def test_empty_list(self):
        strings = []
        loaded_strings = task_func(strings)
        self.assertEqual(strings, loaded_strings, 'The loaded strings should match the input strings.')
