from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import os
class TestCases(unittest.TestCase):
    def base(self, json_path, key, contents):
        # Create JSON file
        with open(json_path, 'w') as file:
            json.dump(contents, file)
        # Run function
        df = task_func(json_path, key)
        # Check key is removed
        self.assertFalse(key in df.columns)
        # Check JSON file is updated
        with open(json_path, 'r') as file:
            data = json.load(file)
        self.assertFalse(key in data[0])
        # Remove JSON file
        os.remove(json_path)
    def test_case_1(self):
        self.base('data.json', 'ele', [{'ele': 1, 'a': 2}, {'ele': 3, 'a': 4}])
    def test_case_2(self):
        self.base('data.json', 'ele', [{'ele': 1, 'a': 2}, {'ele': 3, 'a': 4}, {'ele': 5, 'a': 6}])
    def test_case_3(self):
        self.base('x.json', 'zzz', [{'zzz': 1, 'a': 2}, {'zzz': 3, 'a': 4}])
    def test_case_4(self):
        self.base('g.json', 'ele', [{'ele': 1, 'a': 2}, {'ele': 3, 'a': 4}])
    def test_case_5(self):
        self.base('data.json', 'ele', [{'ele': 1, 'a': 2}, {'ele': 3, 'a': 4}])
