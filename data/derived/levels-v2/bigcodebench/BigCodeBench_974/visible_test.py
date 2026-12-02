from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import tempfile
import pathlib

class TestCases(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_source_dir = pathlib.Path(self.temp_dir.name) / 'testf817-source'
        self.test_target_dir = pathlib.Path(self.temp_dir.name) / 'testf817-target'
        self.test_source_dir.mkdir(parents=True, exist_ok=True)
        self.test_target_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_files(self, paths):
        for path in paths:
            full_path = self.test_source_dir / path
            full_path.parent.mkdir(parents=True, exist_ok=True)
            full_path.touch()

    def test_case_1(self):
        target_dir_before = list(self.test_target_dir.iterdir())
        result = task_func(str(self.test_source_dir), str(self.test_target_dir))
        target_dir_after = list(self.test_target_dir.iterdir())
        self.assertEqual(result, ('testf817-source', []))
        self.assertEqual(target_dir_before, target_dir_after)

    def test_case_2(self):
        self.create_files(['file1.txt'])
        result = task_func(str(self.test_source_dir), str(self.test_target_dir))
        self.assertEqual(result, ('testf817-source', ['file1.txt']))
        self.assertEqual(list(self.test_target_dir.iterdir()), [self.test_target_dir / 'file1.txt'])

    def test_case_3(self):
        self.create_files(['file1.txt', 'file2.txt', 'file3.txt'])
        result = task_func(str(self.test_source_dir), str(self.test_target_dir))
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], 'testf817-source')
        self.assertEqual(sorted(result[1]), sorted(['file1.txt', 'file2.txt', 'file3.txt']))
        self.assertEqual(sorted(self.test_target_dir.iterdir()), sorted([self.test_target_dir / 'file1.txt', self.test_target_dir / 'file2.txt', self.test_target_dir / 'file3.txt']))
