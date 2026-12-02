from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import tempfile
import unittest

class TestCases(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        if self.temp_dir.name + '/test/path' in sys.path:
            sys.path.remove(self.temp_dir.name + '/test/path')
        if self.temp_dir.name + '/another/test/path' in sys.path:
            sys.path.remove(self.temp_dir.name + '/another/test/path')

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_1(self):
        result = task_func(self.temp_dir.name + '/path/to/whatever')
        self.assertEqual(result, self.temp_dir.name + '/path/to/whatever')
        self.assertTrue(self.temp_dir.name + '/path/to/whatever' in sys.path)
        self.assertTrue(Path(self.temp_dir.name + '/path/to/whatever').exists())

    def test_2(self):
        result = task_func(self.temp_dir.name + '/test/path')
        self.assertEqual(result, self.temp_dir.name + '/test/path')
        self.assertTrue(self.temp_dir.name + '/test/path' in sys.path)
        self.assertTrue(Path(self.temp_dir.name + '/test/path').exists())

    def test_3(self):
        task_func(self.temp_dir.name + '/another/test/path')
        self.assertTrue(Path(self.temp_dir.name + '/another/test/path').exists())
