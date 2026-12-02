from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest
class TestCases(unittest.TestCase):
    
    def test_case_1(self):
        # Test with a mix of non-empty and empty lists.
        input_data = [[1, 2, 3], [], [4, 5, 6]]
        result = task_func(input_data)
        self.assertTrue(result["mean"] < 100)
        self.assertTrue(result["median"] < 100)
        self.assertTrue(result["mode"] < 100)
    def test_case_2(self):
        # Test with all non-empty lists.
        input_data = [[7, 8, 9], [10, 11, 12], [13, 14, 15]]
        result = task_func(input_data, 4)
        combined_data = [7, 8, 9, 10, 11, 12, 13, 14, 15]
        self.assertEqual(result["mean"], np.mean(combined_data))
        self.assertEqual(result["median"], np.median(combined_data))
        self.assertEqual(result["mode"], stats.mode(combined_data).mode)
    def test_case_3(self):
        # Test with all empty lists.
        input_data = [[], [], []]
        result = task_func(input_data)
        self.assertTrue(result["mean"] < 100)
        self.assertTrue(result["median"] < 100)
        self.assertTrue(result["mode"] < 100)
    def test_case_4(self):
        # Test with lists containing both negative and positive integers.
        input_data = [[-1, -2, -3], [4, 5, 6], [-7, -8, -9]]
        result = task_func(input_data, 2)
        combined_data = [-1, -2, -3, 4, 5, 6, -7, -8, -9]
        self.assertEqual(result["mean"], np.mean(combined_data))
        self.assertEqual(result["median"], np.median(combined_data))
        self.assertEqual(result["mode"], stats.mode(combined_data).mode)
    def test_case_5(self):
        # Test with a single list.
        input_data = [[1, 2, 3, 4, 5]]
        result = task_func(input_data)
        self.assertEqual(result["mean"], np.mean(input_data[0]))
        self.assertEqual(result["median"], np.median(input_data[0]))
        self.assertEqual(result["mode"], stats.mode(input_data[0]).mode)
