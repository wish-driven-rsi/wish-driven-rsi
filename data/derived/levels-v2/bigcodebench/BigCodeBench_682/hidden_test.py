from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
class TestCases(unittest.TestCase):
    def test_case_1(self):
        self.assertEqual(task_func({
            'dict1': {'ale': 1, 'ele': 2, 'ile': 3},
            'dict2': {'ele': 4, 'ole': 5, 'ule': 6},
            'dict3': {'ile': 7, 'ale': 8, 'ele': 9}
        }), {'ale': math.sin(9), 'ile': math.sin(10), 'ole': math.sin(5), 'ule': math.sin(6)})
    def test_case_2(self):
        self.assertEqual(task_func({
            'aaa': {'zzz': 1, 'yyy': 2, 'xxx': 3},
            'bbb': {'yyy': 4, 'xxx': 5, 'www': 6},
            'ccc': {'xxx': 7, 'www': 8, 'ele': 9},
            'ddd': {'www': 10, 'ele': 11, 'zzz': 12}
        }), {'zzz': math.sin(13), 'yyy': math.sin(6), 'xxx': math.sin(15), 'www': math.sin(24)})
    def test_case_3(self):
        self.assertEqual(task_func({
            'x': {'a': 1, 'b': 2, 'c': 3},
            'y': {'b': 4, 'c': 5, 'd': 6},
            'z': {'c': 7, 'd': 8, 'e': 9}
        }), {'a': math.sin(1), 'b': math.sin(6), 'c': math.sin(15), 'd': math.sin(14), 'e': math.sin(9)})
    def test_case_4(self):
        self.assertEqual(task_func({
            'x': {'a': 1, 'b': 2, 'c': 3},
            'y': {'b': 4, 'c': 5, 'd': 6},
            'z': {'c': 7, 'd': 8, 'ele': 9}
        }), {'a': math.sin(1), 'b': math.sin(6), 'c': math.sin(15), 'd': math.sin(14)})
    def test_case_5(self):
        self.assertEqual(task_func({
            1: {1: 1, 2: 2, 3: 3},
            2: {2: 4, 3: 5, 4: 6},
            3: {3: 7, 4: 8, 5: 9}
        }), {1: math.sin(1), 2: math.sin(6), 3: math.sin(15), 4: math.sin(14), 5: math.sin(9)})
