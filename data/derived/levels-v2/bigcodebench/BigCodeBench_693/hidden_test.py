from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
class TestCases(unittest.TestCase):
    def test_case_1(self):
        df = task_func([(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12)], ['A', 'B', 'C', 'D'])
        self.assertEqual(df.shape, (3, 4))
        self.assertEqual(df.columns.tolist(), ['A', 'B', 'C', 'D'])
        self.assertEqual(df['A'].tolist(), [-1.224744871391589, 0.0, 1.224744871391589])
    def test_case_2(self):
        df = task_func([(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12)], ['A', 'B', 'C', 'D'])
        self.assertEqual(df.shape, (3, 4))
        self.assertEqual(df.columns.tolist(), ['A', 'B', 'C', 'D'])
        self.assertEqual(df['B'].tolist(), [-1.224744871391589, 0.0, 1.224744871391589])
    def test_case_3(self):
        df = task_func([(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12)], ['A', 'B', 'C', 'D'])
        self.assertEqual(df.shape, (3, 4))
        self.assertEqual(df.columns.tolist(), ['A', 'B', 'C', 'D'])
        self.assertEqual(df['C'].tolist(), [-1.224744871391589, 0.0, 1.224744871391589])
    def test_case_4(self):
        df = task_func([(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12)], ['A', 'B', 'C', 'D'])
        self.assertEqual(df.shape, (3, 4))
        self.assertEqual(df.columns.tolist(), ['A', 'B', 'C', 'D'])
        self.assertEqual(df['D'].tolist(), [-1.224744871391589, 0.0, 1.224744871391589])
    def test_case_5(self):
        df = task_func([(0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)], ['A', 'B', 'C', 'D'])
        self.assertEqual(df.shape, (3, 4))
        self.assertEqual(df.columns.tolist(), ['A', 'B', 'C', 'D'])
        self.assertEqual(df['A'].tolist(), [0.0, 0.0, 0.0])
