from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import numpy as np
import pandas as pd
class TestCases(unittest.TestCase):
    def test_case_1(self):
        # Test basic case - data and format correctness
        df = task_func(10, seed=0)
        default_columns = ["A", "B", "C", "D", "E"]
        self.assertEqual(df.shape, (10, 5))
        for column in default_columns:
            self.assertEqual(df.dtypes[column], np.float64)
        self.assertEqual(len(set(df.columns)), len(default_columns))
    def test_case_2(self):
        # Test custom columns
        custom_columns = ["X", "Y", "Z"]
        df = task_func(5, columns=custom_columns, seed=0)
        self.assertTrue(all(column in custom_columns for column in df.columns))
        # assert first 2 rows data
        self.assertEqual(set(df.iloc[0].tolist()), {0.5488135039273248, 0.7151893663724195, 0.6027633760716439})
        
    def test_case_3(self):
        # Test custom rows
        for n_rows in [1, 10, 50]:
            df = task_func(n_rows)
            self.assertEqual(len(df), n_rows)
    def test_case_4(self):
        df = task_func(5, seed=42)
        self.assertEqual(set(df.iloc[0].tolist()), {0.3745401188473625, 0.9507143064099162, 0.7319939418114051, 0.5986584841970366, 0.15601864044243652})
    def test_case_5(self):
        # Test handling edge cases - negative rows
        with self.assertRaises(ValueError):
            task_func(-1)
    def test_case_6(self):
        # Test handling empty columns
        df = task_func(5, columns=[])
        self.assertTrue(df.empty)
    def test_case_7(self):
        # Test handling duplicate columns
        df = task_func(5, columns=["A", "A", "B", "B", "C"], seed=0)
        self.assertEqual(len(df.columns), 3)
