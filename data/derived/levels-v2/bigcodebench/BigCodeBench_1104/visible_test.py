from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from unittest.mock import patch
import time
import shutil

class TestCases(unittest.TestCase):

    def setUp(self):
        self.test_dir = 'testdir_task_func'
        os.makedirs(self.test_dir, exist_ok=True)
        f = open(self.test_dir + '/script4.py', 'w')
        f.write("print('Hello from script4')")
        f.close()
        f = open(self.test_dir + '/script1.py', 'w')
        f.write("import time\ntime.sleep(10)\nprint('waiting')")
        f.close()
        f = open(self.test_dir + '/script2.py', 'w')
        f.close()
        f = open(self.test_dir + '/script3.py', 'w')
        f.write("import time\ntime.sleep(62)\nprint('waiting')")
        f.close()
        self.temp_dir = 'testdir_f_947/temp_dir'
        os.makedirs(self.temp_dir, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    @patch('subprocess.call', return_value=None)
    def test_case_1(self, mock_subprocess):
        result = task_func('/path/to/short_script.py', 10)
        self.assertEqual(result, 'Script executed successfully.')

    def test_case_2(self):
        result = task_func(self.test_dir + '/script1.py', 3)
        self.assertEqual(result, 'Terminating process due to timeout.')

    @patch('subprocess.call', return_value=None)
    def test_case_3(self, mock_subprocess):
        result = task_func('/path/to/short_script.py')
        self.assertEqual(result, 'Script executed successfully.')
