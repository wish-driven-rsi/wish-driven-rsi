from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd
import os
import shutil
import tempfile

class TestCases(unittest.TestCase):

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.files = {'file1.csv': pd.DataFrame({'Name': ['Alice', 'Bob'], 'Age': [25, 30]}), 'file2.csv': pd.DataFrame({'Name': ['Charlie'], 'Age': [35]}), 'file3.csv': pd.DataFrame({'Name': ['David', 'Eve'], 'Age': [45, 55], 'Gender': ['Male', 'Female']}), 'file4.csv': pd.DataFrame({'Name': ['Faythe'], 'Animal': ['Cat']})}
        for filename, df in self.files.items():
            df.to_csv(os.path.join(self.test_dir, filename), index=False)

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_with_multiple_files(self):
        result = task_func(self.test_dir, ['file1.csv', 'file2.csv'])
        expected_df = pd.concat([self.files['file1.csv'], self.files['file2.csv']], ignore_index=True)
        pd.testing.assert_frame_equal(result, expected_df)

    def test_with_different_columns(self):
        result = task_func(self.test_dir, ['file1.csv', 'file3.csv', 'file4.csv'])
        expected_df = pd.concat([self.files['file1.csv'], self.files['file3.csv'], self.files['file4.csv']], ignore_index=True)
        pd.testing.assert_frame_equal(result, expected_df)

    def test_with_empty_list(self):
        result = task_func(self.test_dir, [])
        self.assertTrue(result.empty)
