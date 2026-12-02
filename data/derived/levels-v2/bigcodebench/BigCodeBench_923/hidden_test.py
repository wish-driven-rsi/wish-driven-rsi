from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd
class TestCases(unittest.TestCase):
    
    def test_case_1(self):
        random.seed(0)  # Initialize random seed
        result_df = task_func(['John Doe', 'Jane Smith'], ['gmail.com', 'yahoo.com'], 2)
        self.assertTrue(isinstance(result_df, pd.DataFrame))
        self.assertEqual(len(result_df), 2)
        self.assertTrue(set(result_df.columns) == {'Name', 'Email'})
        self.assertTrue(all(result_df['Email'].str.contains('[at]')))
        
    def test_case_2(self):
        random.seed(0)  # Initialize random seed
        result_df = task_func(['Alice'], ['outlook.com'], 1)
        self.assertTrue(isinstance(result_df, pd.DataFrame))
        self.assertEqual(len(result_df), 1)
        self.assertTrue(set(result_df.columns) == {'Name', 'Email'})
        self.assertTrue(all(result_df['Email'].str.contains('[at]')))
        
    def test_case_3(self):
        random.seed(0)  # Initialize random seed
        with self.assertRaises(ValueError):
            task_func(['John Doe'], ['gmail.com'], 2)
            
    def test_case_4(self):
        random.seed(0)  # Initialize random seed
        with self.assertRaises(ValueError):
            task_func(['John Doe', 'Jane Smith'], [], 2)
            
    def test_case_5(self):
        random.seed(0)  # Initialize random seed
        result_df = task_func(['John Doe', 'Jane Smith', 'Bob'], ['gmail.com', 'yahoo.com'], 3)
        self.assertTrue(isinstance(result_df, pd.DataFrame))
        self.assertEqual(len(result_df), 3)
        self.assertTrue(set(result_df.columns) == {'Name', 'Email'})
        self.assertTrue(all(result_df['Email'].str.contains('[at]')))
