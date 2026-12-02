from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd
import re

class TestCases(unittest.TestCase):

    def test_case_1(self):
        input_data = ['a, b', 'c, d, e']
        df = task_func(input_data, seed=42)
        self.assertEqual(len(df), 2)
        self.assertListEqual(df['Original String'].tolist(), input_data)
        self.assertNotEqual(df['Original String'].tolist(), df['Randomized String'].tolist())
        self.assertSetEqual(set(df['Original String'].tolist()[0].split(', ')), set(df['Randomized String'].tolist()[0].split(', ')))

    def test_case_2(self):
        input_data = []
        df = task_func(input_data)
        self.assertEqual(len(df), 0)

    def test_case_3(self):
        input_data = ['a', 'b', 'c']
        df = task_func(input_data)
        self.assertListEqual(df['Original String'].tolist(), df['Randomized String'].tolist())
