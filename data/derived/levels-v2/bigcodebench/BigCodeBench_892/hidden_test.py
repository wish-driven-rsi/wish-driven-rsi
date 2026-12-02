from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
class TestCases(unittest.TestCase):
    
    def test_case_1(self):
        result = task_func(['abcd}def}', 'pqrs}tuv}', 'wxyz}123}', '456}789}', '0ab}cde}'])
        total_counts = sum(result.values())
        self.assertEqual(total_counts, 10)
        for key in result:
            self.assertTrue(1 <= key <= 2)
    def test_case_2(self):
        result = task_func(['abcd', 'pqrs', 'wxyz', '456', '0ab'])
        total_counts = sum(result.values())
        self.assertEqual(total_counts, 10)
        self.assertTrue(0 in result)
        self.assertEqual(result[0], 10)
    def test_case_3(self):
        result = task_func(['a}b}c}d', 'p}q}r}s', 'w}x}y}z', '4}5}6', '0}a}b'])
        total_counts = sum(result.values())
        self.assertEqual(total_counts, 10)
        for key in result:
            self.assertTrue(2 <= key <= 4)
    def test_case_4(self):
        result = task_func([])
        self.assertEqual(result, Counter())
    def test_case_5(self):
        result = task_func(['a}b}c}d}e}f}g}h}i}j}k}l}'])
        total_counts = sum(result.values())
        self.assertEqual(total_counts, 10)
        self.assertTrue(12 in result)
        self.assertEqual(result[12], 10)
