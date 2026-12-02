from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from faker import Faker
import os
import shutil
import csv
class TestCases(unittest.TestCase):
    def setUp(self):
        self.test_dir = "test_files"
        os.makedirs(self.test_dir, exist_ok=True)
    def tearDown(self):
        shutil.rmtree(self.test_dir)
    def test_valid_data(self):
        fake = Faker()
        data = [(fake.name(), str(fake.random_int(min=20, max=90)), fake.job()) for _ in range(10)]
        headers = ['Name', 'Age', 'Occupation']
        file_path = os.path.join(self.test_dir, 'test_valid.csv')
        result_path = task_func(data, file_path, headers)
        self.assertTrue(os.path.exists(result_path))
        with open(result_path, newline='') as csvfile:
            reader = csv.reader(csvfile)
            header_row = next(reader)
            self.assertEqual(header_row, headers)
            for i, row in enumerate(reader):
                self.assertEqual(tuple(row), data[i])
    def test_empty_data(self):
        fake = Faker()
        data = []
        headers = ['Name', 'Age', 'Occupation']
        file_path = os.path.join(self.test_dir, 'test_empty.csv')
        result_path = task_func(data, file_path, headers)
        self.assertTrue(os.path.exists(result_path))
        with open(result_path, newline='') as csvfile:
            reader = csv.reader(csvfile)
            header_row = next(reader)
            self.assertEqual(header_row, headers)
            with self.assertRaises(StopIteration):
                next(reader)
    def test_incomplete_tuples(self):
        fake = Faker()
        data = [(fake.name(), ), (fake.name(), str(fake.random_int(min=20, max=90)))]
        headers = ['Name', 'Age', 'Occupation']
        file_path = os.path.join(self.test_dir, 'test_incomplete.csv')
        result_path = task_func(data, file_path, headers)
        self.assertTrue(os.path.exists(result_path))
        with open(result_path, newline='') as csvfile:
            reader = csv.reader(csvfile)
            header_row = next(reader)
            self.assertEqual(header_row, headers)
            for row in reader:
                self.assertTrue(all(value or value == '' for value in row))
    def test_file_overwrite(self):
        fake = Faker()
        data_initial = [(fake.name(), str(fake.random_int(min=20, max=90)), fake.job())]
        headers = ['Name', 'Age', 'Occupation']
        file_path = os.path.join(self.test_dir, 'test_overwrite.csv')
        task_func(data_initial, file_path, headers)
        data_new = [(fake.name(), str(fake.random_int(min=20, max=90)), fake.job()) for _ in range(5)]
        result_path = task_func(data_new, file_path, headers)
        self.assertTrue(os.path.exists(result_path))
        with open(result_path, newline='') as csvfile:
            reader = csv.reader(csvfile)
            header_row = next(reader)
            self.assertEqual(header_row, headers)
            content = list(reader)
            self.assertEqual(len(content), len(data_new))
            self.assertNotEqual(content[0], data_initial[0])
    def test_invalid_file_path(self):
        fake = Faker()
        data = [(fake.name(), str(fake.random_int(min=20, max=90)), fake.job())]
        headers = ['Name', 'Age', 'Occupation']
        file_path = None
        with self.assertRaises(Exception):
            task_func(data, file_path, headers)
