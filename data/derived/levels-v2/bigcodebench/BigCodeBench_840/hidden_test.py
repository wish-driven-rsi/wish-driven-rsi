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
        # Create a temporary directory for each test case
        self.test_dir = tempfile.mkdtemp()
    def tearDown(self):
        # Remove the temporary directory after each test
        shutil.rmtree(self.test_dir)
    def test_basic_functionality(self):
        # Test with default parameters
        file_path = task_func(os.path.join(self.test_dir, 'data.csv'), 100)
        self.assertTrue(os.path.exists(file_path))
        df = pd.read_csv(file_path)
        self.assertEqual(len(df), 100)
        self.assertEqual(len(df.columns), 5)
    def test_custom_dimensions(self):
        # Test with custom dimensions
        file_path = task_func(os.path.join(self.test_dir, 'data_custom.csv'), 50, 7)
        self.assertTrue(os.path.exists(file_path))
        df = pd.read_csv(file_path)
        self.assertEqual(len(df), 50)
        self.assertEqual(len(df.columns), 7)
    def test_empty_file(self):
        # Test generating an empty file
        file_path = task_func(os.path.join(self.test_dir, 'empty.csv'), 0, 5)
        self.assertTrue(os.path.exists(file_path))
        df = pd.read_csv(file_path)
        self.assertEqual(len(df), 0)
    def test_random_seed(self):
        # Test reproducibility with a random seed
        file_path1 = task_func(os.path.join(self.test_dir, 'data_seed.csv'), 20, 5, 42)
        file_path2 = task_func(os.path.join(self.test_dir, 'data_seed.csv'), 20, 5, 42)
        df1 = pd.read_csv(file_path1)
        df2 = pd.read_csv(file_path2)
        pd.testing.assert_frame_equal(df1, df2)
    def test_no_columns(self):
        # Test with zero columns
        file_path = task_func(os.path.join(self.test_dir, 'no_columns.csv'), 10, 0)
        self.assertTrue(os.path.exists(file_path))
        with open(file_path, 'r') as file:
            data = file.read()
        # Expect the file to contain only the headers or be empty
        self.assertTrue(data == '' or all([x.strip() == '' for x in data.split(',')]))
