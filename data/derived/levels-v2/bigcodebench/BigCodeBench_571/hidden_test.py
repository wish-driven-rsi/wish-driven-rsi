from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd
import os
class TestCases(unittest.TestCase):
    def test_valid_input(self):
        def sample_func(x, y=1): return x + y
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
    def test_invalid_file_path(self):
        with self.assertRaises(ValueError):
            task_func([lambda x: x], 123)
    def test_io_error(self):
        def sample_func(x): return x
        with self.assertRaises(IOError):
            task_func([sample_func], '/invalidpath/test.csv')
    def test_lambda_function(self):
        task_func([lambda x: x], 'test.csv')
        df = pd.read_csv('test.csv')
        self.assertTrue(df.loc[0, 'Is Lambda'])
    def tearDown(self):
        try:
            os.remove('test.csv')
        except OSError:
            pass
    
    def test_multiple_functions(self):
        def func_a(x): return x * 2
        def func_b(x, y=1): return x + y
        lambda_func = lambda x: x ** 2
        task_func([func_a, func_b, lambda_func], 'test.csv')
        df = pd.read_csv('test.csv')
        # Check if all functions are listed
        expected_names = ['func_a', 'func_b', '<lambda>']
        self.assertListEqual(list(df['Function Name']), expected_names)
        # Check number of arguments
        self.assertEqual(df.loc[df['Function Name'] == 'func_a', 'Number of Arguments'].values[0], 1)
        self.assertEqual(df.loc[df['Function Name'] == 'func_b', 'Number of Arguments'].values[0], 2)
        self.assertEqual(df.loc[df['Function Name'] == '<lambda>', 'Number of Arguments'].values[0], 1)
        # Check if lambda is correctly identified
        self.assertFalse(df.loc[df['Function Name'] == 'func_a', 'Is Lambda'].values[0])
        self.assertFalse(df.loc[df['Function Name'] == 'func_b', 'Is Lambda'].values[0])
        self.assertTrue(df.loc[df['Function Name'] == '<lambda>', 'Is Lambda'].values[0])
