from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd
from sklearn.utils._param_validation import InvalidParameterError

class TestCases(unittest.TestCase):

    def setUp(self):
        self.df = {'a': [1, 2, 3, 4, 5], 'b': [4, 5, 6, 7, 8], 'c': [7, 8, 9, 10, 11]}

    def shape_testing_helper(self, expected_train_len, expected_test_len, split_data):
        X_train, X_test, y_train, y_test = split_data
        self.assertTrue(len(X_train) == expected_train_len)
        self.assertTrue(len(y_train) == expected_train_len)
        self.assertTrue(len(X_test) == expected_test_len)
        self.assertTrue(len(y_test) == expected_test_len)

    def test_case_1(self):
        X_train, X_test, y_train, y_test = task_func(self.df, 'b')
        self.assertEqual('a', X_train.columns[0])
        self.assertEqual('b', y_train.name)
        self.assertNotIn('c', X_train.columns)
        self.shape_testing_helper(4, 1, (X_train, X_test, y_train, y_test))

    def test_case_2(self):
        X_train, X_test, y_train, y_test = task_func(self.df, 'a', column_to_remove='b')
        self.assertEqual('c', X_train.columns[0])
        self.assertEqual('a', y_train.name)
        self.assertNotIn('b', X_train.columns)
        self.shape_testing_helper(4, 1, (X_train, X_test, y_train, y_test))

    def test_case_3(self):
        X_train, X_test, y_train, y_test = task_func(self.df, 'a', column_to_remove='FOO')
        self.assertEqual('a', y_train.name)
        self.assertIn('b', X_train.columns)
        self.assertIn('c', X_train.columns)
        self.shape_testing_helper(4, 1, (X_train, X_test, y_train, y_test))
