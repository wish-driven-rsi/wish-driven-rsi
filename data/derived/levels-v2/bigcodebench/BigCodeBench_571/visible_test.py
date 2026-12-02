from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd
import os

class TestCases(unittest.TestCase):

    def test_valid_input(self):

        def sample_func(x, y=1):
            return x + y
        task_func([sample_func], 'test.csv')
        df = pd.read_csv('test.csv')
        self.assertEqual(df.loc[0, 'Function Name'], 'sample_func')
        self.assertEqual(df.loc[0, 'Number of Arguments'], 2)
        self.assertIsNotNone(df.loc[0, 'Defaults'])
        self.assertFalse(df.loc[0, 'Is Lambda'])

    def test_empty_function_list(self):
        with self.assertRaises(ValueError):
            task_func([], 'test.csv')

    def test_invalid_function_list(self):
        with self.assertRaises(ValueError):
            task_func([1, 2, 3], 'test.csv')

    def tearDown(self):
        try:
            os.remove('test.csv')
        except OSError:
            pass
