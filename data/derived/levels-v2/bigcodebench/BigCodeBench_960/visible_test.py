from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        result = task_func('Hello123', seed=1)
        self.assertEqual(len(result), 8)
        for i, char in enumerate('Hello123'):
            if char.isalpha():
                self.assertTrue(result[i].isalpha())
            elif char.isdigit():
                self.assertTrue(result[i].isdigit())

    def test_case_2(self):
        result = task_func('ABC', seed=2)
        self.assertEqual(len(result), 3)
        self.assertTrue(all((char.isalpha() for char in result)))

    def test_case_3(self):
        result = task_func('123', seed=3)
        self.assertEqual(len(result), 3)
        self.assertTrue(all((char.isdigit() for char in result)))
