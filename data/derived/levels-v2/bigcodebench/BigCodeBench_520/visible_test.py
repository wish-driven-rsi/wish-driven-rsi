from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import collections
import matplotlib.pyplot as plt

class TestCases(unittest.TestCase):

    def test_case_1(self):
        data = [{'apple': 5}, {'apple': 7}, {'apple': 3}]
        sales, _ = task_func(data)
        expected_sales = {'apple': 15}
        self.assertDictEqual(sales, expected_sales)

    def test_case_2(self):
        data = [{'apple': 10, 'banana': 15, 'cherry': 12, 'date': 10}, {'apple': 12, 'banana': 20, 'cherry': 14, 'date': 9}, {'apple': 15, 'banana': 18, 'cherry': 15, 'date': 8}, {'apple': 11, 'banana': 17, 'cherry': 13, 'date': 7}]
        sales, _ = task_func(data)
        expected_sales = {'apple': 48, 'banana': 70, 'cherry': 54, 'date': 34}
        self.assertDictEqual(sales, expected_sales)

    def test_case_3(self):
        data = [{'apple': 1}, {'banana': 2}, {'cherry': 3}]
        sales, _ = task_func(data)
        expected_sales = {'apple': 1, 'banana': 2, 'cherry': 3}
        self.assertDictEqual(sales, expected_sales)

    def tearDown(self):
        plt.close('all')
