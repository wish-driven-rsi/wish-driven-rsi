from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import numpy as np

class TestCases(unittest.TestCase):

    def setUp(self):
        random.seed(42)

    def test_default_input(self):
        result = task_func()
        expected_output = ['I', 'F', 'G', 'J', 'E', 'A', 'B', 'H', 'D', 'C']
        self.assertEqual(result.tolist(), expected_output)

    def test_custom_list_input(self):
        input_list = ['X', 'Y', 'Z', 'W', 'V', 'U']
        result = task_func(input_list)
        expected_output = ['V', 'X', 'U', 'W', 'Y', 'Z']
        self.assertEqual(result.tolist(), expected_output)

    def test_empty_list(self):
        result = task_func([])
        self.assertEqual(len(result), 0)
