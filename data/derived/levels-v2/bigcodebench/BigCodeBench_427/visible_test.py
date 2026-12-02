from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

class TestCases(unittest.TestCase):

    def setUp(self):
        self.df1_sample = pd.DataFrame({'id': [1, 2, 3], 'feature1': [1, 2, 3], 'feature2': [1, 2, 3], 'feature3': [1, 2, 3]})
        self.df2_sample = pd.DataFrame({'id': [1, 2, 3], 'target': [6, 15, 24]})

    def tearDown(self):
        plt.close('all')

    def test_case_1(self):
        result = task_func(self.df1_sample, self.df2_sample)
        for coef_actual, coef_expected in zip(result['coefficients'], [3.0, 3.0, 3.0]):
            self.assertAlmostEqual(coef_actual, coef_expected, places=7)
        self.assertAlmostEqual(result['intercept'], -3.0, places=7)

    def test_case_2(self):
        result = task_func(self.df1_sample, self.df2_sample)
        self.assertTrue(isinstance(result['residuals_plot'], plt.Axes))

    def test_case_3(self):
        df1 = pd.DataFrame({'id': [1, 2, 3], 'feature1': [2, 4, 6], 'feature2': [2, 4, 6], 'feature3': [2, 4, 6]})
        df2 = pd.DataFrame({'id': [1, 2, 3], 'target': [12, 30, 48]})
        result = task_func(df1, df2)
        self.assertEqual(len(result['residuals_plot'].collections), 1)
