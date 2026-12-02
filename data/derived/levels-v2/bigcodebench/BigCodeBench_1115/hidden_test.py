from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import random
class TestCases(unittest.TestCase):
    def test_case_1(self):
        random.seed(0)
        d = {'EMP$$': 2, 'MAN$$': 2}
        emp_ids = task_func(d)
        self.assertEqual(len(emp_ids), 4)
        self.assertTrue(all(id.startswith('EMP$$') or id.startswith('MAN$$') for id in emp_ids))
        
    def test_case_2(self):
        random.seed(0)
        d = {'HR$$': 3}
        emp_ids = task_func(d)
        self.assertEqual(len(emp_ids), 3)
        self.assertTrue(all(id.startswith('HR$$') for id in emp_ids))
        
    def test_case_3(self):
        random.seed(0)
        d = {'DEV$$': 1, 'HR$$': 1, 'EMP$$': 1, 'MAN$$': 1}
        emp_ids = task_func(d)
        self.assertEqual(len(emp_ids), 4)
        
    def test_case_4(self):
        random.seed(0)
        d = {}
        emp_ids = task_func(d)
        self.assertEqual(len(emp_ids), 0)
        
    def test_case_5(self):
        random.seed(0)
        d = {'DEV$$': 5}
        emp_ids = task_func(d)
        self.assertEqual(len(emp_ids), 5)
        self.assertTrue(all(id.startswith('DEV$$') for id in emp_ids))
