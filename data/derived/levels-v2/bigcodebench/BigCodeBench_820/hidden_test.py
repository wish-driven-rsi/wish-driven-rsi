from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
class TestCases(unittest.TestCase):
    def test_positive_scenario(self):
        """
        Test with positive num_words and word_length.
        This test case checks if the function correctly generates a list of words where each word has the specified length.
        It ensures that the length of the returned list and the length of each word in the list are correct.
        """
        result = task_func(5, 3)
        self.assertEqual(len(result), 5, "The length of the returned list is incorrect.")
        for word in result:
            self.assertEqual(len(word), 3, "The length of a word in the list is incorrect.")
    
    def test_zero_words(self):
        """
        Test when num_words is 0.
        This test case checks the function's behavior when no words are requested.
        The function should return an empty list in this scenario.
        """
        result = task_func(0, 3)
        self.assertEqual(result, [], "The function should return an empty list when num_words is 0.")
    
    def test_zero_length(self):
        """
        Test when word_length is 0.
        This test case checks the function's behavior when the requested word length is 0.
        The function should return a list of empty strings in this scenario.
        """
        result = task_func(5, 0)
        self.assertEqual(result, [''] * 5, "The function should return a list of empty strings when word_length is 0.")
    
    def test_negative_values(self):
        """
        Test with negative num_words and word_length.
        This test case checks the function's behavior when negative values are passed as input parameters.
        The function should raise a ValueError in this scenario.
        """
        with self.assertRaises(ValueError):
            task_func(5, -3)
        with self.assertRaises(ValueError):
            task_func(-5, -3)
    
    def test_non_integer_inputs(self):
        """
        Test with non-integer num_words and word_length.
        This test case checks the function's behavior when non-integer values are passed as input parameters.
        The function should raise a TypeError in this scenario.
        """
        with self.assertRaises(TypeError, msg="The function should raise a TypeError for non-integer values"):
            task_func(5.5, 3)
        
        with self.assertRaises(TypeError, msg="The function should raise a TypeError for non-integer values"):
            task_func(5, "3")
