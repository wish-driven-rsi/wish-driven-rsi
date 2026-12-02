from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
class TestCases(unittest.TestCase):
    def test_case_1(self):
        'rng reproducability'
        r_squared1, _ = task_func(random_seed=42)
        r_squared2, _ = task_func(random_seed=42)
        self.assertEqual(r_squared1, r_squared2)
    def test_case_2(self):
        'default params'
        r_squared, model = task_func(num_samples=1000)
        self.assertTrue(0 <= r_squared <= 1)
        self.assertTrue(isinstance(model, LinearRegression))
        
    def test_case_3(self):
        'noise strength'
        r_squared, model = task_func(noise_strength=0, random_seed=24)
        self.assertAlmostEqual(r_squared, 1)
        self.assertTrue(isinstance(model, LinearRegression))
    def test_case_4(self):
        'test set too small'
        self.assertRaises(Exception, task_func, {'num_samples': 10, 'test_size': 0.1})
    def test_case_5(self):
        r_squared, model = task_func(num_samples=1000, noise_strength=1000, random_seed=24, test_size=0.3)
        self.assertTrue(r_squared < 0.2)
        self.assertTrue(isinstance(model, LinearRegression))
