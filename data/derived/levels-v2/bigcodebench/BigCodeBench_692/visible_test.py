from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        df = task_func([(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12)])
        self.assertEqual(df.shape, (3, 4))
        self.assertEqual(df.iloc[0, 0], math.sin(1))
        self.assertEqual(df.iloc[0, 1], math.sin(2))
        self.assertEqual(df.iloc[0, 2], math.sin(3))
        self.assertEqual(df.iloc[0, 3], math.sin(4))
        self.assertEqual(df.iloc[1, 0], math.sin(5))
        self.assertEqual(df.iloc[1, 1], math.sin(6))
        self.assertEqual(df.iloc[1, 2], math.sin(7))
        self.assertEqual(df.iloc[1, 3], math.sin(8))
        self.assertEqual(df.iloc[2, 0], math.sin(9))
        self.assertEqual(df.iloc[2, 1], math.sin(10))
        self.assertEqual(df.iloc[2, 2], math.sin(11))
        self.assertEqual(df.iloc[2, 3], math.sin(12))

    def test_case_2(self):
        df = task_func([(1, 2, 3, 4)])
        self.assertEqual(df.shape, (1, 4))
        self.assertEqual(df.iloc[0, 0], math.sin(1))
        self.assertEqual(df.iloc[0, 1], math.sin(2))
        self.assertEqual(df.iloc[0, 2], math.sin(3))
        self.assertEqual(df.iloc[0, 3], math.sin(4))

    def test_case_3(self):
        df = task_func([(1, 2, 3, 4), (5, 6, 7, 8)])
        self.assertEqual(df.shape, (2, 4))
        self.assertEqual(df.iloc[0, 0], math.sin(1))
        self.assertEqual(df.iloc[0, 1], math.sin(2))
        self.assertEqual(df.iloc[0, 2], math.sin(3))
        self.assertEqual(df.iloc[0, 3], math.sin(4))
        self.assertEqual(df.iloc[1, 0], math.sin(5))
        self.assertEqual(df.iloc[1, 1], math.sin(6))
        self.assertEqual(df.iloc[1, 2], math.sin(7))
        self.assertEqual(df.iloc[1, 3], math.sin(8))
