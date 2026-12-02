from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from unittest.mock import patch, mock_open

class TestCases(unittest.TestCase):

    def test_return_type(self):
        """ Test that the function returns a list. """
        with patch('builtins.open', mock_open(read_data='word1,word2,word1')):
            result = task_func('dummy_path.csv', ',')
        self.assertIsInstance(result, list)

    def test_tuple_structure(self):
        """ Test that each element in the list is a tuple with two elements. """
        with patch('builtins.open', mock_open(read_data='word1,word2,word1')):
            result = task_func('dummy_path.csv', ',')
        for item in result:
            self.assertIsInstance(item, tuple)
            self.assertEqual(len(item), 2)

    def test_word_count(self):
        """ Test if the function correctly counts the occurrences of words. """
        with patch('builtins.open', mock_open(read_data='word1\nword2\nword1')):
            result = task_func('dummy_path.csv', ',')
        self.assertIn(('word1', 2), result)
        self.assertIn(('word2', 1), result)
