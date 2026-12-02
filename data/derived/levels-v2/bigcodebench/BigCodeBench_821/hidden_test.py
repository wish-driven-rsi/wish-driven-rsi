from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from faker import Faker
class TestCases(unittest.TestCase):
    def test_case_1(self):
        start = time.time()
        result = task_func()
        end = time.time()
        exec_time = end - start
        self.assertAlmostEqual(exec_time, 5, places=0)
        self.assertEqual(len(result), 5)
    def test_case_2(self):
        start = time.time()
        result = task_func(0.2, 1)
        end = time.time()
        exec_time = end - start
        self.assertAlmostEqual(exec_time, 0.2, places=1)
        self.assertEqual(len(result), 1)
    def test_case_3(self):
        delay = 0.1
        threads = 10
        start = time.time()
        result = task_func(delay, threads)
        end = time.time()
        exec_time = end - start
        self.assertAlmostEqual(exec_time, delay*threads, places=0)
        self.assertEqual(len(result), 10)
    def test_case_4(self):
        result = task_func(num_threads=0)
        self.assertEqual(len(result), 0)
    def test_case_5(self):
        'test for exact return string'
        fake = Faker()
        num_threads = fake.random_int(min=1, max=20)
        result = task_func(num_threads=num_threads)
        self.assertEqual(len(result), num_threads)
        for i in range(num_threads):
            self.assertIn(f'Delay in thread {i} completed', result)
