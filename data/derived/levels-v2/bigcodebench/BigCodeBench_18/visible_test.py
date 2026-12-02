from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import csv
import os
import tempfile

class TestCases(unittest.TestCase):

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.small_csv_path = os.path.join(self.test_dir, 'small.csv')
        self.medium_csv_path = os.path.join(self.test_dir, 'medium.csv')
        self.large_csv_path = os.path.join(self.test_dir, 'large.csv')
        self.non_csv_path = os.path.join(self.test_dir, 'test.txt')
        with open(self.small_csv_path, 'w', newline='') as file:
            writer = csv.writer(file)
            for i in range(10):
                writer.writerow([f'row{i}', f'value{i}'])
        with open(self.medium_csv_path, 'w', newline='') as file:
            writer = csv.writer(file)
            for i in range(100):
                writer.writerow([f'row{i}', f'value{i}'])
        with open(self.large_csv_path, 'w', newline='') as file:
            writer = csv.writer(file)
            for i in range(1000):
                writer.writerow([f'row{i}', f'value{i}'])
        with open(self.non_csv_path, 'w') as file:
            file.write('This is a test text file.')

    def tearDown(self):
        for filename in os.listdir(self.test_dir):
            file_path = os.path.join(self.test_dir, filename)
            os.remove(file_path)

    def test_small_csv(self):
        """Test splitting and shuffling a small CSV file."""
        split_files = task_func(self.small_csv_path)
        self.assertTrue(len(split_files) > 0, 'No files were split.')
        self.assertNotEqual(self._read_csv(self.small_csv_path), self._read_csv(split_files[0]), 'Rows are not shuffled.')
        for filename in split_files:
            os.remove(filename)

    def test_medium_csv(self):
        """Test splitting and shuffling a medium CSV file."""
        split_files = task_func(self.medium_csv_path)
        self.assertTrue(len(split_files) > 0, 'No files were split.')
        self.assertNotEqual(self._read_csv(self.medium_csv_path), self._read_csv(split_files[0]), 'Rows are not shuffled.')
        for filename in split_files:
            os.remove(filename)

    def test_large_csv(self):
        """Test splitting and shuffling a large CSV file."""
        split_files = task_func(self.large_csv_path)
        self.assertTrue(len(split_files) > 0, 'No files were split.')
        self.assertNotEqual(self._read_csv(self.large_csv_path), self._read_csv(split_files[0]), 'Rows are not shuffled.')
        for filename in split_files:
            os.remove(filename)

    def _read_csv(self, filepath):
        """Helper method to read CSV file and return content."""
        with open(filepath, 'r') as f:
            reader = csv.reader(f)
            return list(reader)
