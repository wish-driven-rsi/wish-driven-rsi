from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        input_data = [[1, 2, 3], [], [4, 5, 6]]
        output = task_func(input_data)
        for inner_list in output:
            self.assertTrue(0.0 <= min(inner_list) <= 1.0)
            self.assertTrue(0.0 <= max(inner_list) <= 1.0)
            self.assertTrue(len(inner_list) <= 5)

    def test_case_2(self):
        input_data = [[10, 20, 30, 40, 50], [], [60, 70, 80, 90, 100]]
        output = task_func(input_data)
        for inner_list in output:
            self.assertTrue(0.0 <= min(inner_list) <= 1.0)
            self.assertTrue(0.0 <= max(inner_list) <= 1.0)
            self.assertEqual(len(inner_list), 5)

    def test_case_3(self):
        input_data = [[], [], []]
        output = task_func(input_data)
        for inner_list in output:
            self.assertTrue(0.0 <= min(inner_list) <= 1.0)
            self.assertTrue(0.0 <= max(inner_list) <= 1.0)
            self.assertEqual(len(inner_list), 5)
