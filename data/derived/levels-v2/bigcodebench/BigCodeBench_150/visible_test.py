from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd

class TestCases(unittest.TestCase):

    def setUp(self):
        self.product_dict = {'Apple': [100, 2.5], 'Orange': [80, 3.5], 'Banana': [120, 1.5]}

    def test_case_1(self):
        product_keys = ['Apple']
        report, ax = task_func(self.product_dict, product_keys)
        self.assertEqual(len(report), 1)
        self.assertIn('Apple', report['Product'].values)
        self.assertAlmostEqual(report['Average Price'].iloc[0], 2.5)
        self.assertAlmostEqual(report['Average Profit'].iloc[0], 250.0)

    def test_case_2(self):
        product_keys = ['Apple', 'Orange']
        report, ax = task_func(self.product_dict, product_keys)
        self.assertEqual(len(report), 2)
        self.assertTrue(all((item in ['Apple', 'Orange'] for item in report['Product'].values)))
        expected_avg_price = (2.5 + 3.5) / 2
        expected_avg_profit = (250.0 + 280.0) / 2
        self.assertTrue(all(report['Average Price'] == expected_avg_price))
        self.assertTrue(all(report['Average Profit'] == expected_avg_profit))

    def test_case_3(self):
        product_keys = []
        report, ax = task_func(self.product_dict, product_keys)
        self.assertTrue(report.empty)
