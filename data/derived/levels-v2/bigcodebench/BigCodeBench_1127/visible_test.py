from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import os
import tempfile

class TestCases(unittest.TestCase):

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.test_file1 = os.path.join(self.test_dir, 'file1.txt')
        self.test_file2 = os.path.join(self.test_dir, 'file2.txt')
        with open(self.test_file1, 'w') as f:
            f.write('Hello World')
        with open(self.test_file2, 'w') as f:
            f.write('Goodbye World')

    def tearDown(self):
        os.remove(self.test_file1)
        os.remove(self.test_file2)
        os.rmdir(self.test_dir)

    def test_simple_path_without_files(self):
        result = task_func('Docs/src/', '/')
        expected = [('Docs', None), ('/', None), ('src', None), ('/', None)]
        self.assertEqual(result, expected)

    def test_path_with_file_but_no_hashing(self):
        result = task_func('Docs/src/file.txt', '/')
        expected = [('Docs', None), ('/', None), ('src', None), ('/', None), ('file.txt', None)]
        self.assertEqual(result, expected)

    def test_complex_path_with_no_files(self):
        result = task_func('Dir1/file1/Dir2/file2.txt', '/')
        expected = [('Dir1', None), ('/', None), ('file1', None), ('/', None), ('Dir2', None), ('/', None), ('file2.txt', None)]
        self.assertEqual(result, expected)
