from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest

class TestCases(unittest.TestCase):

    def test_default_parameters(self):
        df = task_func(seed=42)
        self.assertEqual(df.shape, (1000, 5))
        condition = ((df >= 10) | (df == -1)).all().all()
        self.assertTrue(condition, 'DataFrame contains values less than 10 that were not replaced with -1')

    def test_custom_data_size_and_columns(self):
        df = task_func(data_size=10, column_names=['X', 'Y'], seed=55)
        self.assertEqual(df.shape, (10, 2))
        condition = ((df >= 10) | (df == -1)).all().all()
        self.assertTrue(condition, 'DataFrame contains values less than 10 that were not replaced with -1')

    def test_correct_replacement_of_values(self):
        df = task_func(data_size=100, seed=0)
        self.assertTrue(((df >= 10) | (df == -1)).all().all(), 'Not all values less than 10 were replaced with -1')
