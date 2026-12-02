from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        input_text = 'This is a simple test.'
        expected_output = {'simple': 1, 'test': 1}
        self.assertDictEqual(task_func(input_text), expected_output)

    def test_case_2(self):
        input_text = 'Some words are repeated more than once. Repeated words are common.'
        expected_output = {'words': 2, 'repeated': 1, 'Repeated': 1, 'common': 1}
        self.assertDictEqual(task_func(input_text), expected_output)

    def test_case_3(self):
        input_text = 'Python programming language.'
        expected_output = {'Python': 1, 'programming': 1, 'language': 1}
        self.assertDictEqual(task_func(input_text), expected_output)
