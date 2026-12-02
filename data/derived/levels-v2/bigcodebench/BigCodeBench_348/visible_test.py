from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from unittest.mock import patch
import doctest

class TestCases(unittest.TestCase):

    @patch('subprocess.check_output')
    @patch('os.kill')
    def test_case_1(self, mock_os_kill, mock_subprocess_check_output):
        mock_subprocess_check_output.return_value = b'1234\n5678\n91011\n'
        result = task_func('python')
        self.assertEqual(result, 3)

    @patch('subprocess.check_output')
    @patch('os.kill')
    def test_case_2(self, mock_os_kill, mock_subprocess_check_output):
        mock_subprocess_check_output.return_value = b''
        result = task_func('java')
        self.assertEqual(result, 0)

    @patch('subprocess.check_output')
    @patch('os.kill')
    def test_case_3(self, mock_os_kill, mock_subprocess_check_output):
        mock_subprocess_check_output.return_value = b'1234\n5678\n'
        result = task_func('node')
        self.assertEqual(result, 2)
