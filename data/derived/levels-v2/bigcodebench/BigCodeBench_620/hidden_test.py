from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
class TestCases(unittest.TestCase):
    
    def test_case_1(self):
        result = task_func([[2, 3], [5, 6]])
        self.assertEqual(result.shape, (2*3, 5*6))
        self.assertTrue((result.values >= 1).all())
        self.assertTrue((result.values <= 100).all())
    def test_case_2(self):
        result = task_func([[1, 1], [1, 1]])
        self.assertEqual(result.shape, (1*1, 1*1))
        self.assertTrue((result.values >= 1).all())
        self.assertTrue((result.values <= 100).all())
    def test_case_3(self):
        result = task_func([[4, 5], [2, 3]])
        self.assertEqual(result.shape, (4*5, 2*3))
        self.assertTrue((result.values >= 1).all())
        self.assertTrue((result.values <= 100).all())
    def test_case_4(self):
        result = task_func([[3, 2], [6, 5]])
        self.assertEqual(result.shape, (3*2, 6*5))
        self.assertTrue((result.values >= 1).all())
        self.assertTrue((result.values <= 100).all())
    def test_case_5(self):
        result = task_func([[7, 8], [1, 2]])
        self.assertEqual(result.shape, (7*8, 1*2))
        self.assertTrue((result.values >= 1).all())
        self.assertTrue((result.values <= 100).all())
