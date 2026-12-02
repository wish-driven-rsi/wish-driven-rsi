from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import codecs
import random
import string
import hashlib

class TestCases(unittest.TestCase):

    def test_case_1(self):
        random.seed(0)
        hashed_password = task_func()
        self.assertEqual(len(hashed_password), 64)

    def test_case_2(self):
        random.seed(0)
        hashed_password = task_func(15)
        self.assertEqual(len(hashed_password), 64)

    def test_case_3(self):
        random.seed(0)
        hashed_password = task_func(salt='custom_salt')
        self.assertEqual(len(hashed_password), 64)
