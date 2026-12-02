from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import os
import csv
from faker import Faker

class TestCases(unittest.TestCase):
    fake = Faker()

    def setUp(self):
        self.file_path = self.generate_random_file_path()

    def tearDown(self):
        if os.path.exists(self.file_path):
            os.remove(self.file_path)

    def generate_random_file_path(self):
        return f'{self.fake.file_name(extension='csv')}'

    def test_case_1(self):
        rows = 10
        returned_path = task_func(self.file_path, rows, seed=12)
        self.assertTrue(os.path.exists(returned_path))
        expected = [['Name', 'Age', 'Gender', 'Country'], ['MRRDA', '43', 'Female', 'Canada'], ['QLWFA', '59', 'Male', 'Australia'], ['JIFOF', '52', 'Non-Binary', 'Canada'], ['RUCXV', '52', 'Male', 'USA'], ['ZLLRZ', '54', 'Female', 'India'], ['OZXON', '25', 'Female', 'India'], ['KPMJA', '25', 'Male', 'Canada'], ['JJRRC', '35', 'Female', 'Canada'], ['JOTEJ', '47', 'Male', 'India'], ['ARBFP', '55', 'Male', 'UK']]
        with open(returned_path, 'r') as csv_file:
            reader = csv.reader(csv_file)
            self.assertEqual(list(reader), expected)

    def test_case_2(self):
        rows = 1000
        returned_path = task_func(self.file_path, rows, seed=13)
        self.assertTrue(os.path.exists(returned_path))
        with open(returned_path, 'r') as csv_file:
            reader = csv.reader(csv_file)
            self.assertEqual(len(list(reader)), rows + 1)

    def test_case_3(self):
        rows = 0
        returned_path = task_func(self.file_path, rows, seed=123)
        self.assertTrue(os.path.exists(returned_path))
        with open(returned_path, 'r') as csv_file:
            reader = csv.reader(csv_file)
            self.assertEqual(list(reader), [['Name', 'Age', 'Gender', 'Country']])
