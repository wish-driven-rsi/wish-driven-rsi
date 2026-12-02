from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import numpy as np

class TestCases(unittest.TestCase):

    def test_basic_string(self):
        s = 'This is a test string.'
        result = task_func(s)
        self.assertIsInstance(result, np.ndarray)
        self.assertTrue(np.sum(result) > 0)

    def test_empty_string(self):
        s = ''
        result = task_func(s)
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(np.sum(result), 0)

    def test_string_with_special_characters(self):
        s = "Hello! How's the test going? Good?"
        result = task_func(s)
        self.assertIsInstance(result, np.ndarray)
        self.assertTrue(np.sum(result) > 0)
