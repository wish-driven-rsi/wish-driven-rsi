from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        text = 'This is a sample text. This text is for testing.'
        expected_output = {'sample': 1, 'text': 2, 'testing': 1}
        self.assertEqual(task_func(text), expected_output)

    def test_case_2(self):
        text = 'The quick brown fox jumped over the lazy dog.'
        expected_output = {'quick': 1, 'brown': 1, 'fox': 1, 'jumped': 1, 'lazy': 1, 'dog': 1}
        self.assertEqual(task_func(text), expected_output)

    def test_case_3(self):
        text = 'Hello, world! How are you today?'
        expected_output = {'hello': 1, 'world': 1, 'today': 1}
        self.assertEqual(task_func(text), expected_output)
