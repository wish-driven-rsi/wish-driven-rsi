from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd

class TestCases(unittest.TestCase):
    default_seed = 42

    def test_case_1(self):
        data_list = ['lamp, bag, mirror', 'table, chair, bag, lamp']
        result = task_func(data_list, seed=self.default_seed)
        self.assertEqual(result['Original String'].tolist(), data_list)
        self.assertNotEqual(result['Original String'][0], result['Modified String'][0])
        self.assertNotEqual(result['Original String'][1], result['Modified String'][1])

    def test_case_2(self):
        data_list = ['apple, orange, banana']
        result = task_func(data_list, seed=self.default_seed)
        self.assertEqual(result['Original String'].tolist(), data_list)
        self.assertNotEqual(result['Original String'][0], result['Modified String'][0])

    def test_case_3(self):
        data_list = ['a, b, c', 'd, e, f', 'g, h, i', 'j, k, l', 'm, n, o']
        result = task_func(data_list, seed=self.default_seed)
        self.assertEqual(result['Original String'].tolist(), data_list)
        for idx in range(len(data_list)):
            self.assertNotEqual(result['Original String'][idx], result['Modified String'][idx])
