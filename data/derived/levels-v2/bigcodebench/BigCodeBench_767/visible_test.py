from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        result = task_func([['Pizza', 'Burger'], ['Pizza', 'Coke'], ['Pasta', 'Coke']])
        assert isinstance(result, dict)
        assert sum(result.values()) == 3

    def test_case_2(self):
        result = task_func([[1, 2], [3, 4], [5, 6]])
        assert isinstance(result, dict)
        assert sum(result.values()) == 3

    def test_case_3(self):
        result = task_func([['Pizza', 1], [2, 'Coke'], ['Pasta', 3]])
        assert isinstance(result, dict)
        assert sum(result.values()) == 3
