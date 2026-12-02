from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import tempfile
import shutil
import os
import configparser

class TestCases(unittest.TestCase):

    def setUp(self):
        self.test_data_dir = tempfile.mkdtemp()
        self.archive_dir = tempfile.mkdtemp()
        self.valid_config_path = os.path.join(self.test_data_dir, 'valid_config.ini')
        config = configparser.ConfigParser()
        config['Project'] = {'directory': self.test_data_dir}
        with open(self.valid_config_path, 'w') as configfile:
            config.write(configfile)
        self.invalid_config_path = os.path.join(self.test_data_dir, 'invalid_config.ini')
        config['Project'] = {'directory': '/path/to/nonexistent/directory'}
        with open(self.invalid_config_path, 'w') as configfile:
            config.write(configfile)

    def tearDown(self):
        shutil.rmtree(self.test_data_dir)
        shutil.rmtree(self.archive_dir)

    def test_valid_project_directory(self):
        result = task_func(self.valid_config_path, self.archive_dir)
        self.assertTrue(result)

    def test_invalid_project_directory(self):
        with self.assertRaises(FileNotFoundError):
            task_func(self.invalid_config_path, self.archive_dir)

    def test_archive_creation(self):
        task_func(self.valid_config_path, self.archive_dir)
        archive_file = os.path.join(self.archive_dir, os.path.basename(self.test_data_dir) + '.zip')
        self.assertTrue(os.path.isfile(archive_file))
