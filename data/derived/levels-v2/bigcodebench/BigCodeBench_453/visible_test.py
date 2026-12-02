from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import re

class TestCases(unittest.TestCase):

    def test_correct_length(self):
        self.assertEqual(len(task_func(5, '^[a-z]*$')), 5)

    def test_pattern_matching(self):
        self.assertTrue(re.match('^[a-z]+$', task_func(5, '^[a-z]+$')))

    def test_lowercase_letters(self):
        self.assertTrue(re.match('^[a-z]{10}$', task_func(10, '^[a-z]{10}$')))
