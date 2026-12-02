from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import tempfile
from pathlib import Path

class TestCases(unittest.TestCase):

    def setUp(self):
        self.valid_extensions = ['.txt', '.docx', '.xlsx', '.csv']

    def test_case_1(self):
        with tempfile.TemporaryDirectory() as source_dir, tempfile.TemporaryDirectory() as target_dir:
            result = task_func(source_dir, target_dir)
            self.assertEqual(result, 0, 'Should return 0 for an empty source directory.')

    def test_case_2(self):
        with tempfile.TemporaryDirectory() as source_dir, tempfile.TemporaryDirectory() as target_dir:
            for i in range(3):
                Path(f'{source_dir}/file_{i}').touch()
            result = task_func(source_dir, target_dir)
            self.assertEqual(result, 0, 'Should return 0 for files with non-matching extensions.')

    def test_case_3(self):
        with tempfile.TemporaryDirectory() as source_dir, tempfile.TemporaryDirectory() as target_dir:
            extensions = self.valid_extensions + ['.pdf', '.jpg']
            for i, ext in enumerate(extensions):
                Path(f'{source_dir}/file_{i}{ext}').touch()
            result = task_func(source_dir, target_dir)
            self.assertTrue(result == len(self.valid_extensions))
