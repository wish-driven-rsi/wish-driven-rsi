from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from unittest.mock import patch

class TestCases(unittest.TestCase):

    def test_case_identical_strings(self):
        self.assertEqual(task_func('test', 'test'), (1.0, 1.0))

    def test_case_different_strings(self):
        self.assertEqual(task_func('test', 'different'), (0.0, 0.3076923076923077))

    def test_case_empty_strings(self):
        self.assertEqual(task_func('', ''), (0.0, 1.0))
