from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import numpy as np
import statistics
from unittest.mock import patch

class TestCases(unittest.TestCase):

    @patch('random.randint', return_value=50)
    def test_case_1(self, mock_randint):
        """Tests with small numbers and default range."""
        T1 = (('1', '2'), ('2', '3'), ('3', '4'))
        mean, median, mode = task_func(T1)
        total_elements = sum(map(int, sum(T1, ())))
        self.assertEqual(total_elements, 15)
        self.assertTrue(isinstance(mean, float))
        self.assertTrue(isinstance(median, float))
        self.assertTrue(isinstance(mode, int))

    @patch('random.randint', return_value=50)
    def test_case_2(self, mock_randint):
        """Tests with mid-range numbers and default range."""
        T1 = (('1', '2', '3'), ('4', '5'), ('6', '7', '8', '9'))
        mean, median, mode = task_func(T1)
        self.assertEqual(mean, 50.0)
        self.assertEqual(median, 50.0)
        self.assertEqual(mode, 50)

    @patch('random.randint', return_value=25)
    def test_case_3(self, mock_randint):
        """Tests with adjusted range to 50, checks new bounds."""
        T1 = (('1', '2', '3'), ('4', '5'), ('6', '7', '8', '9'))
        mean, median, mode = task_func(T1, RANGE=50)
        self.assertEqual(mean, 25.0)
        self.assertEqual(median, 25.0)
        self.assertEqual(mode, 25)
