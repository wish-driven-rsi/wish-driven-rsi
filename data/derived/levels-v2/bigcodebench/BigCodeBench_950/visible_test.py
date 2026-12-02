from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import numpy as np

class TestCases(unittest.TestCase):

    def test_case_1(self):
        U, s, Vh = task_func(seed=3)
        self.assertEqual(U.shape, (3, 3))
        self.assertEqual(s.shape, (2,))
        self.assertEqual(Vh.shape, (2, 2))
        self.assertTrue(np.all(s >= 0))

    def test_case_2(self):
        U, s, Vh = task_func(5, 5, seed=42)
        self.assertEqual(U.shape, (5, 5))
        self.assertEqual(s.shape, (5,))
        self.assertEqual(Vh.shape, (5, 5))
        self.assertTrue(np.all(s >= 0))

    def test_case_3(self):
        U, s, Vh = task_func(2, 3, seed=12)
        self.assertEqual(U.shape, (2, 2))
        self.assertEqual(s.shape, (2,))
        self.assertEqual(Vh.shape, (3, 3))
        self.assertTrue(np.all(s >= 0))
