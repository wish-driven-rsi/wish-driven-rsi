from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import numpy as np
class TestCases(unittest.TestCase):
    def test_case_1(self):
        data = np.array([1, 2, 3, 4, 5, 6, 100])
        result, mean, var = task_func(data)
        self.assertEqual(result, [6])
        self.assertAlmostEqual(mean, 17.2, delta=0.1)
        self.assertAlmostEqual(var, 1142.78, delta=0.1)
    def test_case_2(self):
        data = np.array([1, 2, 3, 4, 5, 6, 7])
        result, mean, var = task_func(data)
        self.assertEqual(result, [])
        self.assertAlmostEqual(mean, 4, delta=0.1)
        self.assertAlmostEqual(var, 4, delta=0.1)
    def test_case_3(self):
        data = np.array([5, 5, 5, 5, 5])
        result, mean, var = task_func(data)
        self.assertEqual(result, [])
        self.assertAlmostEqual(mean, 5, delta=0.1)
        self.assertAlmostEqual(var, 0, delta=0.1)
    def test_case_4(self):
        from faker import Faker
        fake = Faker()
        fake.seed_instance(12)
        data = np.array([fake.random_int(min=0, max=100) for _ in range(10000)])
        result, mean, var = task_func(data)
        self.assertEqual(len(result), 0)
        self.assertAlmostEqual(mean, 50.28, delta=0.1)
        self.assertAlmostEqual(var, 842.86, delta=0.1)
    def test_case_5(self):
        data = np.array([-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 50])
        result, mean, var = task_func(data, threshold=0.5)
        self.assertEqual(result, [0, 1, 2, 11])
        self.assertAlmostEqual(mean, 4.17, delta=0.1)
        self.assertAlmostEqual(var, 200.14, delta=0.1)
