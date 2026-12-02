from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        elements = ['abc', 'def']
        replaced_elements, res = task_func(elements, '.*', 234)
        self.assertEqual(len(replaced_elements), len(elements))
        for element in replaced_elements:
            self.assertTrue(element.startswith('%'))
            self.assertTrue(element.endswith('%'))
        self.assertTrue(res)

    def test_case_2(self):
        elements = ['a']
        pattern = '.*[a-z]{3}.*'
        replaced_elements, res = task_func(elements, pattern, 104)
        self.assertEqual(len(replaced_elements), len(elements))
        for element in replaced_elements:
            self.assertTrue(element.startswith('%'))
            self.assertTrue(element.endswith('%'))
        self.assertFalse(res)

    def test_case_3(self):
        elements = ['abcdefgh', 'ijklmnop', 'qrstuvwxyz']
        replaced_elements, res = task_func(elements, '%+', 101)
        self.assertEqual(len(replaced_elements), len(elements))
        for element in replaced_elements:
            self.assertTrue(element.startswith('%'))
            self.assertTrue(element.endswith('%'))
        self.assertTrue(res)
