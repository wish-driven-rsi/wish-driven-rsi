from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from collections import Counter
from tempfile import TemporaryDirectory
import os

class TestCases(unittest.TestCase):

    def setUp(self):
        self.temp_dir = TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_test_files(self, directory, file_list):
        for file_name in file_list:
            with open(os.path.join(directory, file_name), 'w') as f:
                f.write('Test')

    def test_case_1(self):
        file_names = ['file1.txt', 'file2.docx', 'file3.xlsx', 'file4.csv', 'file5.txt']
        self.create_test_files(self.temp_dir.name, file_names)
        result = task_func(self.temp_dir.name)
        expected = Counter({'.txt': 2, '.docx': 1, '.xlsx': 1, '.csv': 1})
        self.assertEqual(result, expected)

    def test_case_2(self):
        result = task_func(self.temp_dir.name)
        expected = Counter({'.txt': 0, '.docx': 0, '.xlsx': 0, '.csv': 0})
        self.assertEqual(result, expected)

    def test_case_3(self):
        with self.assertRaises(OSError):
            task_func('/path/to/nonexistent/directory')
