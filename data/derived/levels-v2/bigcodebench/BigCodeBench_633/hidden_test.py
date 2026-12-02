from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
class TestCases(unittest.TestCase):
    def test_case_1(self):
        input_text = "The quick brown fox jumps over the lazy dog and the dog was not that quick to respond."
        output = task_func(input_text)
        expected_output = {'quick': 1, 'brown': 1, 'fox': 1, 'jumps': 1, 'lazy': 1, 'dog': 1, 'respond': 1}
        self.assertEqual(output, expected_output)
    def test_case_2(self):
        input_text = "hello hello world"
        output = task_func(input_text)
        expected_output = {'hello': 1, 'world': 1}
        self.assertEqual(output, expected_output)
    def test_case_3(self):
        input_text = "the and is"
        output = task_func(input_text)
        expected_output = {}
        self.assertEqual(output, expected_output)
    def test_case_4(self):
        input_text = ""
        output = task_func(input_text)
        expected_output = {}
        self.assertEqual(output, expected_output)
    def test_case_5(self):
        input_text = "hello1 hello2 hello1"
        output = task_func(input_text)
        expected_output = {'hello1': 1, 'hello2': 1}
        self.assertEqual(output, expected_output)
