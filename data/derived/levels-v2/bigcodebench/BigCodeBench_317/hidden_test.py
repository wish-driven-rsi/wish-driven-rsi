from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest
class TestCases(unittest.TestCase):
    def test_case_1(self):
        input_str = "Adversarial ] input ][[][ i[s []] a [ problem ] in [ machine learning ]"
        output = task_func(input_str)
        expected_output = {
            'adversarial': 0.5773502691896258, 
            'in': 0.5773502691896258, 
            'input': 0.5773502691896258
        }
        self.assertDictEqual(output, expected_output)
    def test_case_2(self):
        input_str = "Alice [1234 Street, City, State] Bob Charlie [5678 Street, AnotherCity, State]"
        output = task_func(input_str)
        expected_output = {
            'alice': 0.5773502691896258, 
            'bob': 0.5773502691896258, 
            'charlie': 0.5773502691896258
        }
        self.assertDictEqual(output, expected_output)
    def test_case_3(self):
        input_str = "No brackets here at all"
        output = task_func(input_str)
        expected_output = {
            'all': 0.4472135954999579, 
            'at': 0.4472135954999579, 
            'brackets': 0.4472135954999579, 
            'here': 0.4472135954999579, 
            'no': 0.4472135954999579
        }
        self.assertDictEqual(output, expected_output)
    def test_case_4(self):
        input_str = "Mix [bracketed content] (and non-bracketed) content"
        output = task_func(input_str)
        expected_output = {
            'and': 0.4472135954999579, 
            'bracketed': 0.4472135954999579, 
            'content': 0.4472135954999579, 
            'mix': 0.4472135954999579, 
            'non': 0.4472135954999579
        }
        self.assertDictEqual(output, expected_output)
    def test_case_5(self):
        input_str = "[Only bracketed content]"
        output = task_func(input_str)
        expected_output = {}
        self.assertDictEqual(output, expected_output)
