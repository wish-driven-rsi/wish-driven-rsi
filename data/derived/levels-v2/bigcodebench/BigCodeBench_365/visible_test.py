from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import os
import doctest

class TestCases(unittest.TestCase):
    file_name = 'word_counts.json'

    def tearDown(self) -> None:
        if os.path.exists(self.file_name):
            os.remove(self.file_name)

    def test_case_1(self):
        self.file_name = task_func(3, self.file_name)
        self.assertTrue(os.path.exists(self.file_name))
        with open(self.file_name, 'r') as f:
            data = json.load(f)
        self.assertEqual(len(data), 3)

    def test_case_2(self):
        self.file_name = task_func(5, self.file_name, 29)
        self.assertTrue(os.path.exists(self.file_name))
        with open(self.file_name, 'r') as f:
            data = json.load(f)
        self.assertEqual(len(data), 5)
        self.assertEqual(data['honeydew'], 1)
        self.assertEqual(data['elderberry'], 1)
        self.assertEqual(data['grape'], 1)
        self.assertEqual(data['cherry'], 1)
        self.assertEqual(data['banana'], 1)

    def test_case_3(self):
        with self.assertRaises(ValueError):
            task_func(0, self.file_name)
