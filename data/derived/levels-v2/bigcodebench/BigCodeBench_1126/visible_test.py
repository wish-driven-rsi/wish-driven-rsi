from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import hashlib

class TestCases(unittest.TestCase):

    def test_case_1(self):
        result = task_func('Special $#! characters   spaces 888323')
        expected = hashlib.sha256('Specialcharactersspaces888323'.encode()).hexdigest()
        self.assertEqual(result, expected)

    def test_case_2(self):
        result = task_func('Hello World!')
        expected = hashlib.sha256('HelloWorld'.encode()).hexdigest()
        self.assertEqual(result, expected)

    def test_case_3(self):
        result = task_func('1234567890')
        expected = hashlib.sha256('1234567890'.encode()).hexdigest()
        self.assertEqual(result, expected)
