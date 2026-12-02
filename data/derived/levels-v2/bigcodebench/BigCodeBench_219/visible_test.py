from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        input_data = [30, 45, 60, 90, 180]
        result = task_func(input_data)
        self.assertEqual(result, (81, 60, 30, 10712, 8460, 8460))

    def test_case_2(self):
        input_data = [0, 90, 180, 270, 360]
        result = task_func(input_data)
        self.assertEqual(result, (180, 180, 0, 24508, 21932, 21932))

    def test_case_3(self):
        input_data = [10, 20, 30, 40, 50]
        result = task_func(input_data)
        self.assertEqual(result, (30, 30, 10, 3296, 2437, 2437))
