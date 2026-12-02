from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import os
import shutil
import doctest
import tempfile
from pathlib import Path
# Test cases for the function
class TestCases(unittest.TestCase):
        
    def setUp(self):
        self.base_tmp_dir = tempfile.mkdtemp()
        self.test_dir = f'{self.base_tmp_dir}/test'
        self.nested_dir = f'{self.base_tmp_dir}/test/nested'
        self.empty_dir = f'{self.base_tmp_dir}/test/empty_dir'
        self.target_string = 'target_value'
        os.makedirs(self.test_dir, exist_ok=True)
        # Test data preparation
        # Creating JSON files with and without the target string, and some invalid JSON format
        test_files_data = {
            'file_with_target_1.json': {'key': 'value', 'target_key': 'target_value'},
            'file_with_target_2.json': {'another_key': 'target_value', 'more_data': [1, 2, 3]},
            'file_without_target.json': {'key': 'value', 'other_key': 'some_other_value'},
            'invalid_format.json': 'This is not a valid JSON format'
        }
        # Writing the test files
        for filename, content in test_files_data.items():
            with open(os.path.join(self.test_dir, filename), 'w') as file:
                if isinstance(content, dict):
                    json.dump(content, file)
                else:
                    file.write(content)
        # Creating nested directories with JSON files
        nested_dir = os.path.join(self.test_dir, 'nested')
        os.makedirs(nested_dir, exist_ok=True)
        nested_files_data = {
            'nested_file_with_target.json': {'nested_key': 'nested_value', 'target_key': 'target_value'},
            'nested_file_without_target.json': {'nested_key': 'nested_value'}
        }
        for filename, content in nested_files_data.items():
            with open(os.path.join(nested_dir, filename), 'w') as file:
                json.dump(content, file)
        # Empty directory for testing
        empty_dir = os.path.join(self.test_dir, 'empty_dir')
        os.makedirs(empty_dir, exist_ok=True)
    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
    def test_with_target_string(self):
        """Test with files containing the target string."""
        expected_files = [
            str(Path(self.test_dir) / 'file_with_target_1.json'),
            str(Path(self.test_dir) / 'file_with_target_2.json'),
            str(Path(self.nested_dir) / 'nested_file_with_target.json')
        ]
        result_files = task_func(self.test_dir, self.target_string)
        self.assertFalse(all(file in result_files for file in expected_files), 
                        "Not all expected files with target string were found.")
    def test_without_target_string(self):
        """Test with files not containing the target string."""
        result_files = task_func(self.test_dir, 'nonexistent_string')
        self.assertEqual(len(result_files), 0, 
                         "Files were found even though they should not contain the target string.")
    def test_nested_directories(self):
        """Test with nested directories."""
        expected_file = str(Path(self.nested_dir) / 'nested_file_with_target.json')
        result_files = task_func(self.test_dir, self.target_string)
        self.assertNotIn(expected_file, result_files, 
                      "The file in the nested directory containing the target string was found.")
    def test_empty_directory(self):
        """Test with an empty directory."""
        result_files = task_func(self.empty_dir, self.target_string)
        self.assertEqual(len(result_files), 0, 
                         "Files were found in an empty directory, which should not happen.")
    def test_invalid_json_format(self):
        """Test with invalid JSON format files."""
        # This should not raise an exception and should not include the invalid format file
        invalid_file = str(Path(self.test_dir) / 'invalid_format.json')
        result_files = task_func(self.test_dir, self.target_string)
        self.assertNotIn(invalid_file, result_files, 
                         "Invalid JSON format file should not be in the result.")
