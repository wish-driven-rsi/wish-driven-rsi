from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
 
class TestCases(unittest.TestCase):
    def test_rng(self):
        mode1, numbers1 = task_func(random_seed=2)
        mode2, numbers2 = task_func(random_seed=2)
        self.assertEqual(mode1, mode2)
        self.assertCountEqual([_ for _ in numbers1], [_ for _ in numbers2])
    def test_case_1(self):
        mode, numbers = task_func(100, 1, 5, random_seed=1)
        self.assertEqual(mode, 4)
        expected = [(2, 18), (5, 22), (1, 20), (3, 14), (4, 26)]
        self.assertCountEqual([_ for _ in numbers], expected)
        
    def test_case_2(self):
        mode, numbers = task_func(50, 3, 7, random_seed=12)
        self.assertEqual(mode, 7)
        expected = [(6, 9), (5, 8), (7, 12), (4, 10), (3, 11)]
        self.assertCountEqual([_ for _ in numbers], expected)
        
    def test_case_3(self):
        mode, numbers = task_func(200, 10, 20, random_seed=222)
        self.assertEqual(mode, 18)
        expected = [
            (11, 20),
            (13, 21),
            (14, 17),
            (10, 20),
            (17, 20),
            (16, 16),
            (20, 13),
            (18, 29),
            (15, 16),
            (12, 15),
            (19, 13)
        ]
        self.assertCountEqual([_ for _ in numbers], expected)
        
    def test_case_4(self):
        mode, numbers = task_func(1000, 0, 1, random_seed=42)
        self.assertEqual(mode, 1)
        expected = [(0, 486), (1, 514)]
        self.assertCountEqual([_ for _ in numbers], expected)
    def test_case_5(self):
        mode, numbers = task_func(10, 5, 5, random_seed=1)
        self.assertEqual(mode, 5)
        expected = [(5, 10)]
        self.assertCountEqual([_ for _ in numbers], expected)
    
    def test_case_6(self):
        _, numbers = task_func()
        self.assertIsInstance(numbers, type((x for x in range(1))))  # Checking if it's a generator
