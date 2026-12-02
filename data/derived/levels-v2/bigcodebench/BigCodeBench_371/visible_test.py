from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import numpy as np
import pandas as pd

class TestCases(unittest.TestCase):

    def test_case_1(self):
        l1 = np.array([10, 20, 30, 40, 50])
        expected_df1 = pd.DataFrame({'Scaled Values': [0.0, 0.25, 0.5, 0.75, 1.0]})
        self.assertTrue(task_func(l1).equals(expected_df1))

    def test_case_2(self):
        l2 = np.array([-10, 0, 10])
        expected_df2 = pd.DataFrame({'Scaled Values': [0.0, 0.5, 1.0]})
        self.assertTrue(task_func(l2).equals(expected_df2))

    def test_case_3(self):
        l3 = np.array([5, 5, 5])
        expected_df3 = pd.DataFrame({'Scaled Values': [0.0, 0.0, 0.0]})
        self.assertTrue(task_func(l3).equals(expected_df3))
