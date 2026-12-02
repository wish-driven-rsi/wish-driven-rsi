from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression

class TestCases(unittest.TestCase):

    def setUp(self):
        np.random.seed(0)

    def test_normal_case(self):
        df = pd.DataFrame({'A': np.random.randint(0, 100, 100), 'B': np.random.randint(0, 100, 100), 'C': np.random.choice([900, 800], 100)})
        predictions, model = task_func(df, seed=12)
        self.assertIsInstance(model, LinearRegression)
        np.testing.assert_almost_equal(predictions, np.array([73.84, 73.74, 73.02, 73.32, 72.66]), decimal=2)

    def test_empty_dataframe(self):
        df = pd.DataFrame()
        predictions = task_func(df)
        self.assertIsNone(predictions)

    def test_missing_columns(self):
        df = pd.DataFrame({'A': np.random.randint(0, 100, 100), 'C': np.random.choice([900, 800], 100)})
        predictions = task_func(df)
        self.assertIsNone(predictions)
