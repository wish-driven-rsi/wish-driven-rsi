from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest

class TestCases(unittest.TestCase):

    def test_with_common_punctuation(self):
        input_text1 = 'Hello, world!'
        input_text2 = "How's it going?"
        expected_output = ('Hello world', 'Hows it going')
        self.assertEqual(task_func(input_text1, input_text2), expected_output)

    def test_with_uncommon_punctuation(self):
        input_text1 = 'Weird«text»with‰symbols'
        input_text2 = 'More»symbols«here†too'
        expected_output = (input_text1, input_text2)
        self.assertEqual(task_func(input_text1, input_text2), expected_output)

    def test_with_numeric_characters(self):
        input_text1 = 'Text with numbers 12345'
        input_text2 = '67890, numbers continue.'
        expected_output = ('Text with numbers 12345', '67890 numbers continue')
        self.assertEqual(task_func(input_text1, input_text2), expected_output)
