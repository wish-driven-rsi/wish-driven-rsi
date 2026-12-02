from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
class TestCases(unittest.TestCase):
    def test_sort_and_display_dict(self):
        my_dict = {3: 'apple', 1: 'banana', 2: 'cherry'}
        table = task_func(my_dict)
        expected_header = '+-----+--------+'
        self.assertIn(expected_header, str(table))
        self.assertIn('banana', str(table))
    def test_empty_dict(self):
        table = task_func({})
        expected_header = '+-----+-------+'
        self.assertIn(expected_header, str(table))
    def test_single_element_dict(self):
        my_dict = {1: 'single'}
        table = task_func(my_dict)
        self.assertIn('single', str(table))
    def test_non_string_values(self):
        my_dict = {1: 100, 2: 200.5}
        table = task_func(my_dict)
        self.assertIn('100', str(table))
        self.assertIn('200.5', str(table))
    def test_string_keys(self):
        my_dict = {'a': 'apple', 'b': 'banana'}
        table = task_func(my_dict)
        self.assertIn('apple', str(table))
        self.assertIn('banana', str(table))
    def test_large_dict(self):
        my_dict = {i: str(i) for i in range(1000)}
        table = task_func(my_dict)
        self.assertEqual(len(table._rows), 1000)
