from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import string

class TestCases(unittest.TestCase):

    def test_case_1(self):
        s = 'This is a test string.'
        expected_output = {letter: s.lower().count(letter) for letter in string.ascii_lowercase}
        result, ax = task_func(s)
        self.assertEqual(result, expected_output)
        self.assertEqual(ax.get_title(), 'Letter Frequencies')
        self.assertEqual(ax.get_xlabel(), 'Letters')
        self.assertEqual(ax.get_ylabel(), 'Frequency')

    def test_case_2(self):
        s = 'abcdefghijklmnopqrstuvwxyz'
        expected_output = {letter: 1 for letter in string.ascii_lowercase}
        result, ax = task_func(s)
        self.assertEqual(result, expected_output)
        self.assertEqual(ax.get_title(), 'Letter Frequencies')
        self.assertEqual(ax.get_xlabel(), 'Letters')
        self.assertEqual(ax.get_ylabel(), 'Frequency')

    def test_case_3(self):
        s = '1234567890!@#$%^&*()'
        expected_output = {letter: 0 for letter in string.ascii_lowercase}
        result, ax = task_func(s)
        self.assertEqual(result, expected_output)
        self.assertEqual(ax.get_title(), 'Letter Frequencies')
        self.assertEqual(ax.get_xlabel(), 'Letters')
        self.assertEqual(ax.get_ylabel(), 'Frequency')

    def tearDown(self):
        plt.close('all')
