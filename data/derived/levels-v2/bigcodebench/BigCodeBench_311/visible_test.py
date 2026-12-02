from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        input_data = [[1, 2, 3], [], [4, 5, 6]]
        result = task_func(input_data)
        self.assertTrue(result['mean'] < 100)
        self.assertTrue(result['median'] < 100)
        self.assertTrue(result['mode'] < 100)

    def test_case_2(self):
        input_data = [[7, 8, 9], [10, 11, 12], [13, 14, 15]]
        result = task_func(input_data, 4)
        combined_data = [7, 8, 9, 10, 11, 12, 13, 14, 15]
        self.assertEqual(result['mean'], np.mean(combined_data))
        self.assertEqual(result['median'], np.median(combined_data))
        self.assertEqual(result['mode'], stats.mode(combined_data).mode)

    def test_case_3(self):
        input_data = [[], [], []]
        result = task_func(input_data)
        self.assertTrue(result['mean'] < 100)
        self.assertTrue(result['median'] < 100)
        self.assertTrue(result['mode'] < 100)
