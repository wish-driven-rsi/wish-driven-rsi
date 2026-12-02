from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
class TestCases(unittest.TestCase):
    def test_case_1(self):
        # Description: Testing with a list where 'Pizza' appears more frequently than other items.
        input_data = [['Pizza', 'Burger'], ['Pizza', 'Coke'], ['Pasta', 'Coke']]
        output = task_func(input_data)
        self.assertEqual(output, 'Pizza')
    
    def test_case_2(self):
        # Description: Testing with a list where 'Burger' appears more frequently than other items.
        input_data = [['Burger', 'Burger'], ['Pizza', 'Coke'], ['Pasta', 'Coke']]
        output = task_func(input_data)
        self.assertEqual(output, 'Burger')
    
    def test_case_3(self):
        # Description: Testing with a list where 'Pasta' appears more frequently than other items.
        input_data = [['Pasta', 'Pasta'], ['Pasta', 'Coke'], ['Pizza', 'Coke']]
        output = task_func(input_data)
        self.assertEqual(output, 'Pasta')
    
    def test_case_4(self):
        # Description: Testing with a list where 'Sushi' appears more frequently than other items.
        input_data = [['Sushi'], ['Sushi', 'Coke'], ['Pizza', 'Coke']]
        output = task_func(input_data)
        self.assertEqual(output, 'Sushi')
    
    def test_case_5(self):
        # Description: Testing with a list where 'Salad' appears more frequently than other items.
        input_data = [['Salad'], ['Salad', 'Coke'], ['Pizza', 'Coke'], ['Salad', 'Burger']]
        output = task_func(input_data)
        self.assertEqual(output, 'Salad')
