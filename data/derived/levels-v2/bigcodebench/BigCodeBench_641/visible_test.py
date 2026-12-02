from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import shutil
OUTPUT_DIR = './output'

class TestCases(unittest.TestCase):

    def setUp(self):
        self.test_dir = OUTPUT_DIR
        if not os.path.exists(self.test_dir):
            os.makedirs(self.test_dir)
        self.test_file1 = os.path.join(self.test_dir, 'test1.txt')
        self.test_file2 = os.path.join(self.test_dir, 'ignore.exe')
        with open(self.test_file1, 'w') as f:
            f.write('This is a test file.')
        with open(self.test_file2, 'w') as f:
            f.write('This file should be ignored.')

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_file_matching(self):
        """Ensure function matches correct files."""
        output_csv = os.path.join(self.test_dir, 'matched_files.csv')
        df = task_func('.*\\.txt$', self.test_dir, output_csv)
        self.assertTrue(os.path.exists(output_csv))
        self.assertIn(self.test_file1, df['File Path'].values)

    def test_no_files_matched(self):
        """Test when no files match the pattern."""
        output_csv = os.path.join(self.test_dir, 'no_match.csv')
        df = task_func('.*\\.md$', self.test_dir, output_csv)
        self.assertTrue(df.empty)

    def test_output_file_creation(self):
        """Ensure the output file is created."""
        output_csv = os.path.join(self.test_dir, 'output_creation.csv')
        _ = task_func('.*\\.txt$', self.test_dir, output_csv)
        self.assertTrue(os.path.exists(output_csv))
