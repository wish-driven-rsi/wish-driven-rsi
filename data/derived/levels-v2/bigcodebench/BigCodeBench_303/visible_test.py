from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        result = task_func('1970-01-01 00:00:00', 'UTC', 'America/New_York')
        self.assertTrue(-1 <= result <= 1)

    def test_case_2(self):
        result = task_func('2050-12-31 23:59:59', 'Asia/Kolkata', 'Europe/London')
        self.assertTrue(-1 <= result <= 1)

    def test_case_3(self):
        result = task_func('2016-06-15 12:00:00', 'UTC', 'America/New_York')
        self.assertTrue(-1 <= result <= 1)
