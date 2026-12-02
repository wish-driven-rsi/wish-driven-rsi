from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import os
import shutil
import tempfile
import csv

class TestCases(unittest.TestCase):

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def create_csv(self, file_name, headers, data):
        path = os.path.join(self.test_dir, file_name)
        with open(path, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=headers)
            writer.writeheader()
            for row in data:
                writer.writerow(row)
        return path

    def test_empty_csv(self):
        file_path = self.create_csv('empty.csv', ['Name', 'Age'], [])
        result = task_func(file_path)
        self.assertEqual(result, {})

    def test_single_entry(self):
        file_path = self.create_csv('single.csv', ['Name', 'Age'], [{'Name': 'John', 'Age': '30'}])
        result = task_func(file_path)
        self.assertEqual(result, {'Name': 'John', 'Age': 30})

    def test_common_values_sorted(self):
        file_path = self.create_csv('common_values.csv', ['Fruit'], [{'Fruit': 'Apple'}, {'Fruit': 'Banana'}, {'Fruit': 'Apple'}, {'Fruit': 'Banana'}, {'Fruit': 'Cherry'}])
        result = task_func(file_path)
        self.assertEqual(result, {'Fruit': 'Apple'})
