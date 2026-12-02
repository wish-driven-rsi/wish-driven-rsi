from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest
class TestCases(unittest.TestCase):
    def test_case_1(self):
        dictionary = {'a': 'apple', 'b': 'banana'}
        new_key = 'c'
        new_value = 'cherry'
        updated_dict, _ = task_func(dictionary, new_key, new_value)
        self.assertEqual(updated_dict, {'a': 'apple', 'b': 'banana', 'c': 'cherry'})
    def test_case_2(self):
        dictionary = {}
        new_key = 'd'
        new_value = 'date'
        updated_dict, _ = task_func(dictionary, new_key, new_value)
        self.assertEqual(updated_dict, {'d': 'date'})
    def test_case_3(self):
        dictionary = {'a': 'apple', 'b': 'apple'}
        new_key = 'c'
        new_value = 'apple'
        updated_dict, _ = task_func(dictionary, new_key, new_value)
        self.assertEqual(updated_dict, {'a': 'apple', 'b': 'apple', 'c': 'apple'})
    def test_case_4(self):
        dictionary = {'e': 'eggplant', 'f': 'fig', 'g': 'grape'}
        new_key = 'h'
        new_value = 'honeydew'
        updated_dict, _ = task_func(dictionary, new_key, new_value)
        self.assertEqual(updated_dict, {'e': 'eggplant', 'f': 'fig', 'g': 'grape', 'h': 'honeydew'})
    def test_case_5(self):
        dictionary = {'i': 'ice cream'}
        new_key = 'i'
        new_value = 'icing'
        updated_dict, _ = task_func(dictionary, new_key, new_value)
        self.assertEqual(updated_dict, {'i': 'icing'})  # The value should be updated
