from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import numpy as np
import tempfile
import json

class TestCases(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_data_paths = []
        test_data = [[{'a': 2, 'b': 3, 'c': 4}], [{'a': 1}], [{'a': 1.5}, {'b': None}], [], [{'a': 1.5, 'c': 4}, {'b': None}]]
        for idx, data in enumerate(test_data, start=1):
            path = self.temp_dir.name + f'/test_data_{idx}.json'
            with open(path, 'w') as f:
                json.dump(data, f)
            self.test_data_paths.append(path)

    def test_case_1(self):
        df = task_func(self.test_data_paths[0])
        self.assertListEqual(df.index.tolist(), ['a', 'b', 'c'])
        self.assertAlmostEqual(df.loc['a', 'mean'], 2.0)
        self.assertAlmostEqual(df.loc['a', 'median'], 2.0)

    def test_case_2(self):
        df = task_func(self.test_data_paths[1])
        self.assertListEqual(df.index.tolist(), ['a'])
        self.assertAlmostEqual(df.loc['a', 'mean'], 1.0)
        self.assertAlmostEqual(df.loc['a', 'median'], 1.0)

    def test_case_3(self):
        df = task_func(self.test_data_paths[2])
        self.assertListEqual(df.index.tolist(), ['a', 'b'])
        self.assertAlmostEqual(df.loc['a', 'mean'], 1.5)
        self.assertAlmostEqual(df.loc['a', 'median'], 1.5)
        self.assertTrue(np.isnan(df.loc['b', 'mean']))
        self.assertTrue(np.isnan(df.loc['b', 'median']))

    def tearDown(self):
        self.temp_dir.cleanup()
