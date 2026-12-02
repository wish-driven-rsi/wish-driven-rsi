from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd

class TestCases(unittest.TestCase):

    def test_case_regular(self):
        data = pd.DataFrame([{'Customer': 'John', 'Category': 'Electronics', 'Sales': 500}, {'Customer': 'Mary', 'Category': 'Home', 'Sales': 300}, {'Customer': 'Peter', 'Category': 'Beauty', 'Sales': 400}, {'Customer': 'Nick', 'Category': 'Sports', 'Sales': 600}])
        expected_output = {'Total Sales': 1800, 'Most Popular Category': 'Electronics'}
        self.assertEqual(task_func(data), expected_output)

    def test_case_with_duplicates(self):
        data = pd.DataFrame([{'Customer': 'John', 'Category': 'Electronics', 'Sales': 500}, {'Customer': 'John', 'Category': 'Fashion', 'Sales': 200}, {'Customer': 'Mary', 'Category': 'Home', 'Sales': 300}, {'Customer': 'Peter', 'Category': 'Beauty', 'Sales': 400}])
        expected_output = {'Total Sales': 1200, 'Most Popular Category': 'Electronics'}
        self.assertEqual(task_func(data), expected_output)

    def test_case_empty(self):
        data = pd.DataFrame([{'Customer': 'John', 'Category': 'Electronics', 'Sales': 500}, {'Customer': 'Mary', 'Category': 'Home', 'Sales': 300}])
        expected_output = {'Total Sales': 800, 'Most Popular Category': 'Electronics'}
        self.assertEqual(task_func(data), expected_output)
