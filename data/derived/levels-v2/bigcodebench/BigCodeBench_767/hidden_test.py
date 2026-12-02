from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
class TestCases(unittest.TestCase):
    # Input 1: Standard nested list with string values
    def test_case_1(self):
        result = task_func([['Pizza', 'Burger'], ['Pizza', 'Coke'], ['Pasta', 'Coke']])
        assert isinstance(result, dict)
        assert sum(result.values()) == 3
    # Input 2: Nested list with numerical values
    def test_case_2(self):
        result = task_func([[1, 2], [3, 4], [5, 6]])
        assert isinstance(result, dict)
        assert sum(result.values()) == 3
    # Input 3: Nested list with mixed string and numerical values
    def test_case_3(self):
        result = task_func([['Pizza', 1], [2, 'Coke'], ['Pasta', 3]])
        assert isinstance(result, dict)
        assert sum(result.values()) == 3
    # Input 4: Empty list
    def test_case_4(self):
        result = task_func([])
        assert isinstance(result, dict)
        assert sum(result.values()) == 0
    # Input 5: Nested list with a single sublist
    def test_case_5(self):
        result = task_func([['Pizza']])
        assert isinstance(result, dict)
        assert sum(result.values()) == 1
