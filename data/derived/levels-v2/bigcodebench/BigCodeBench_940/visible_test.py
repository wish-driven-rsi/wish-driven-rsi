from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        result = task_func('Special $#! characters   spaces 888323')
        expected = {'Special': 1, 'characters': 1, 'spaces': 1, '888323': 1}
        self.assertEqual(result, expected)

    def test_case_2(self):
        result = task_func('Hello hello world')
        expected = {'Hello': 1, 'hello': 1, 'world': 1}
        self.assertEqual(result, expected)

    def test_case_3(self):
        result = task_func('')
        expected = {}
        self.assertEqual(result, expected)
