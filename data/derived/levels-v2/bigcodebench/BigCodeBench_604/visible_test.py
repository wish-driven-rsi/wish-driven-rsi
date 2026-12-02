from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import os
import unittest
import logging
from unittest.mock import patch

class TestCases(unittest.TestCase):

    def setUp(self):
        self.empty_file = './empty_file.cpp'
        with open(self.empty_file, 'w') as f:
            f.write('')

    @patch('subprocess.check_call')
    def test_successful_compilation(self, mock_check_call):
        task_func('example.cpp')
        mock_check_call.assert_called_with(['g++', 'example.cpp', '-o', 'example'])

    @patch('subprocess.check_call', side_effect=subprocess.CalledProcessError(1, ['g++']))
    def test_compilation_failure(self, mock_check_call):
        task_func('example.cpp')
        mock_check_call.assert_called_with(['g++', 'example.cpp', '-o', 'example'])

    @patch('logging.error')
    @patch('subprocess.check_call', side_effect=FileNotFoundError)
    def test_compiler_not_found(self, mock_check_call, mock_logging_error):
        task_func('example.cpp')
        mock_logging_error.assert_called()

    def tearDown(self):
        os.remove(self.empty_file)
