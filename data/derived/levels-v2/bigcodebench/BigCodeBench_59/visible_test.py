from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from unittest.mock import patch

class A:

    def __init__(self, content) -> None:
        self.content = content
        self.text = content

class TestCases(unittest.TestCase):
    """Test cases for the task_func function."""

    @patch('wikipedia.page')
    def test_case_1(self, mock_function):
        mock_function.return_value = A('I want to sleep')
        _ = task_func('Python (programming language)')

    @patch('wikipedia.page')
    def test_case_2(self, mock_function):
        mock_function.return_value = A('I want to sleep because it is important to sleep.')
        _ = task_func('Python (programming language)')

    @patch('wikipedia.page')
    def test_case_3(self, mock_function):
        mock_function.return_value = A('I want to sleep')
        _ = task_func('Python (programming language)')
