from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        text = '$abc def $efg $hij klm $ $abc $abc $hij $hij'
        result = task_func(text)
        expected_words = ['$abc', '$efg', '$hij']
        expected_freqs = [3, 1, 3]
        self.assertListEqual(result['Word'].tolist(), expected_words)
        self.assertListEqual(result['Frequency'].tolist(), expected_freqs)

    def test_case_2(self):
        text = 'This is a test without dollar words.'
        result = task_func(text)
        self.assertEqual(len(result), 0)

    def test_case_3(self):
        text = '$test1 $test2 $test1 $test3'
        result = task_func(text)
        expected_words = ['$test1', '$test2', '$test3']
        expected_freqs = [2, 1, 1]
        self.assertListEqual(result['Word'].tolist(), expected_words)
        self.assertListEqual(result['Frequency'].tolist(), expected_freqs)
