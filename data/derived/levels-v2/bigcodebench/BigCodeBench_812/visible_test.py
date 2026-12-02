from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import tempfile
import os
import tarfile
from pathlib import Path
import shutil

class TestCases(unittest.TestCase):

    def setUp(self):
        self.source_dir = tempfile.mkdtemp()
        self.valid_files = {'test1.txt': 'content', 'test2.doc': 'content', 'AcroTray.exe': 'content', 'sample.exe': 'content'}
        for filename, content in self.valid_files.items():
            with open(os.path.join(self.source_dir, filename), 'w') as f:
                f.write(content)
        self.test_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.test_dir.cleanup)

    def create_test_files(self, files):
        """
        Helper function to create test files in the temporary directory.
        """
        for file_name, content in files.items():
            with open(os.path.join(self.test_dir.name, file_name), 'w') as f:
                f.write(content)

    def tearDown(self):
        shutil.rmtree(self.source_dir)

    def test_valid_files_archived(self):
        files = {'AcroTray.exe': 'content', 'Ignore.exe': 'ignore this'}
        self.create_test_files(files)
        pattern = 'AcroTray\\.exe$'
        tar_file_path = task_func(self.test_dir.name, pattern)
        with tarfile.open(tar_file_path, 'r') as tar:
            archived_files = [m.name for m in tar.getmembers()]
            self.assertIn('AcroTray.exe', archived_files)

    def test_no_matches(self):
        tar_file_path = task_func(self.source_dir, 'non_matching_pattern')
        with tarfile.open(tar_file_path, 'r') as tar:
            self.assertEqual(len(tar.getmembers()), 0)

    def test_with_subdirectories(self):
        sub_dir = Path(self.test_dir.name) / 'subdir'
        sub_dir.mkdir(parents=True, exist_ok=True)
        file_name = 'AcroTray.exe'
        file_path = sub_dir / file_name
        with open(file_path, 'w') as f:
            f.write('content')
        pattern = 'AcroTray\\.exe$'
        tar_file_path = task_func(self.test_dir.name, pattern)
        with tarfile.open(tar_file_path, 'r') as tar:
            archived_files = [m.name for m in tar.getmembers()]
            self.assertIn(os.path.join('subdir', 'AcroTray.exe'), archived_files)
