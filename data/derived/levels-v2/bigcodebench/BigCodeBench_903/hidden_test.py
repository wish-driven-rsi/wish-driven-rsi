from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
class TestCases(unittest.TestCase):
    
    def test_basic_regression(self):
        data = [{'x': 1, 'y': 10, 'z': 5}, {'x': 3, 'y': 15, 'z': 6}, {'x': 2, 'y': 1, 'z': 7}]
        model = task_func(data)
        self.assertIsInstance(model, LinearRegression)
        self.assertEqual(len(model.coef_), 2)
    def test_negative_values(self):
        data = [{'x': -1, 'y': -10, 'z': -5}, {'x': -3, 'y': -15, 'z': -6}, {'x': -2, 'y': -1, 'z': -7}]
        model = task_func(data)
        self.assertIsInstance(model, LinearRegression)
        self.assertEqual(len(model.coef_), 2)
    
    def test_zero_values(self):
        data = [{'x': 0, 'y': 0, 'z': 0}, {'x': 0, 'y': 0, 'z': 0}, {'x': 0, 'y': 0, 'z': 0}]
        model = task_func(data)
        self.assertIsInstance(model, LinearRegression)
        self.assertEqual(len(model.coef_), 2)
    
    def test_different_target(self):
        data = [{'x': 1, 'y': 10, 'z': 5}, {'x': 3, 'y': 15, 'z': 6}, {'x': 2, 'y': 1, 'z': 7}]
        model = task_func(data, target='y')
        self.assertIsInstance(model, LinearRegression)
        self.assertEqual(len(model.coef_), 2)
    
    def test_single_predictor(self):
        data = [{'x': 1, 'z': 5}, {'x': 3, 'z': 6}, {'x': 2, 'z': 7}]
        model = task_func(data, target='z')
        self.assertIsInstance(model, LinearRegression)
        self.assertEqual(len(model.coef_), 1)
