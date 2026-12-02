from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import os
import pandas as pd
import shutil
import tempfile

class TestCases(unittest.TestCase):

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_basic_functionality(self):
        file_path = task_func(os.path.join(self.test_dir, 'data.csv'), 100)
        self.assertTrue(os.path.exists(file_path))
        df = pd.read_csv(file_path)
        self.assertEqual(len(df), 100)
        self.assertEqual(len(df.columns), 5)

    def test_custom_dimensions(self):
        file_path = task_func(os.path.join(self.test_dir, 'data_custom.csv'), 50, 7)
        self.assertTrue(os.path.exists(file_path))
        df = pd.read_csv(file_path)
        self.assertEqual(len(df), 50)
        self.assertEqual(len(df.columns), 7)

    def test_empty_file(self):
        file_path = task_func(os.path.join(self.test_dir, 'empty.csv'), 0, 5)
        self.assertTrue(os.path.exists(file_path))
        df = pd.read_csv(file_path)
        self.assertEqual(len(df), 0)
