from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import shutil
import os
import matplotlib.pyplot as plt

class TestCases(unittest.TestCase):

    def setUp(self):
        self.output_dir = OUTPUT_DIR
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        self.valid_data_csv = os.path.join(self.output_dir, 'valid_data.csv')
        with open(self.valid_data_csv, 'w') as f:
            f.write('date\n2020-01-01\n2021-02-02')
        self.empty_data_csv = os.path.join(self.output_dir, 'empty_data.csv')
        open(self.empty_data_csv, 'w').close()
        self.different_column_data_csv = os.path.join(self.output_dir, 'different_column_data.csv')
        with open(self.different_column_data_csv, 'w') as f:
            f.write('different_date_column\n2020-01-01\n2021-02-02')

    def tearDown(self):
        shutil.rmtree(self.output_dir, ignore_errors=True)

    def test_valid_data(self):
        """Test with valid date data."""
        histogram_plot = task_func(self.valid_data_csv, 'date')
        self.assertIsInstance(histogram_plot, plt.Axes)

    def test_empty_file(self):
        """Test with an empty CSV file."""
        with self.assertRaises(ValueError):
            task_func(self.empty_data_csv, 'date')

    def test_nonexistent_file(self):
        """Test with a nonexistent CSV file path."""
        nonexistent_csv = os.path.join(self.output_dir, 'nonexistent.csv')
        with self.assertRaises(FileNotFoundError):
            task_func(nonexistent_csv, 'date')
