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
        
    def test_case_4(self):
        input_data = [15, 30, 45, 60, 75, 90, 105, 120, 135, 150]
        result = task_func(input_data)
        self.assertEqual(result[:5], (82.5, 82.5, 15, 11366, 6311))
        
    def test_case_5(self):
        input_data = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
        result = task_func(input_data)
        self.assertEqual(result, (32.5, 32.5, 5, 4718, 2431, 6641))
