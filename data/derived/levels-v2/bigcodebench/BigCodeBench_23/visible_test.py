from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        l1 = [0, 0.5, 2, 3, 4]
        l2 = [10, 11, 12, 13, 14]
        self.assertEqual(task_func(l1, l2), 0.5)

    def test_case_2(self):
        l1 = [0, 0.4, 0.6, 3, 4, 5]
        l2 = [10, 11, 12]
        self.assertEqual(task_func(l1, l2), 0.4)

    def test_case_3(self):
        l1 = [0, 0.51]
        l2 = [10, 11, 12, 13]
        self.assertEqual(task_func(l1, l2), 0.51)
