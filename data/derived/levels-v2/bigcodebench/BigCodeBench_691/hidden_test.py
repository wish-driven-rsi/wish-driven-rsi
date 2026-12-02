from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import numpy as np
class TestCases(unittest.TestCase):
    def test_case_1(self):
        df = pd.DataFrame(np.random.rand(500, 2) * 100, columns=['A', 'B'])
        labels = task_func(df)
        self.assertEqual(len(labels), 500)
        self.assertTrue(np.all(np.isin(labels, [0, 1, 2])))
    def test_case_2(self):
        df = pd.DataFrame(np.random.rand(10, 2) * 100, columns=['A', 'B'])
        labels = task_func(df)
        self.assertEqual(len(labels), 10)
        self.assertTrue(np.all(np.isin(labels, [0, 1, 2])))
    def test_case_3(self):
        df = pd.DataFrame(np.random.rand(5, 4) * 100, columns=['A', 'B', 'C', 'D'])
        labels = task_func(df)
        self.assertEqual(len(labels), 5)
        self.assertTrue(np.all(np.isin(labels, [0, 1, 2])))
    def test_case_4(self):
        df = pd.DataFrame(np.random.rand(20, 3) * 100, columns=['A', 'B', 'C'])
        labels = task_func(df)
        self.assertEqual(len(labels), 20)
        self.assertTrue(np.all(np.isin(labels, [0, 1, 2])))
    def test_case_5(self):
        df = pd.DataFrame(np.random.rand(42, 1) * 100, columns=['A'])
        labels = task_func(df)
        self.assertEqual(len(labels), 42)
        self.assertTrue(np.all(np.isin(labels, [0, 1, 2])))
