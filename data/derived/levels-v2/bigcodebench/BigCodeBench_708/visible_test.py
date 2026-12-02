from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import shutil

class TestCases(unittest.TestCase):

    def tearDown(self):
        if os.path.exists('./output'):
            shutil.rmtree('./output')

    def test_case_1(self):
        raw_string = 'eyJrZXkiOiAiVmFsdWUifQ=='
        filename = 'data'
        output_dir = './output'
        expected = './output/data.csv'
        self.assertEqual(task_func(raw_string, filename, output_dir), expected)
        with open(expected, 'r') as f:
            self.assertEqual(f.read(), 'key,Value\n')
        os.remove(expected)

    def test_case_2(self):
        string_before = '{"key": "hello"}'
        raw_string = base64.b64encode(string_before.encode('utf-8')).decode('utf-8')
        filename = 'data'
        output_dir = './output'
        expected = './output/data.csv'
        self.assertEqual(task_func(raw_string, filename, output_dir), expected)
        with open(expected, 'r') as f:
            self.assertEqual(f.read(), 'key,hello\n')
        os.remove(expected)

    def test_case_3(self):
        string_before = '{"key": "hello", "key2": "world"}'
        raw_string = base64.b64encode(string_before.encode('utf-8')).decode('utf-8')
        filename = 'data'
        output_dir = './output'
        expected = './output/data.csv'
        self.assertEqual(task_func(raw_string, filename, output_dir), expected)
        with open(expected, 'r') as f:
            self.assertEqual(f.read(), 'key,hello\nkey2,world\n')
        os.remove(expected)
