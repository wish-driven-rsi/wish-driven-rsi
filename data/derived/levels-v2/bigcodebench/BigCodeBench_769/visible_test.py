from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        input_data = [['Pizza', 'Burger'], ['Pizza', 'Coke'], ['Pasta', 'Coke']]
        output = task_func(input_data)
        self.assertEqual(output, 'Pizza')

    def test_case_2(self):
        input_data = [['Burger', 'Burger'], ['Pizza', 'Coke'], ['Pasta', 'Coke']]
        output = task_func(input_data)
        self.assertEqual(output, 'Burger')

    def test_case_3(self):
        input_data = [['Pasta', 'Pasta'], ['Pasta', 'Coke'], ['Pizza', 'Coke']]
        output = task_func(input_data)
        self.assertEqual(output, 'Pasta')
