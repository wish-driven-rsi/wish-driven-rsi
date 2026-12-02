from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest

class TestCases(unittest.TestCase):

    def setUp(self):
        self.test_dir = 'testdir_task_func'
        os.makedirs(self.test_dir, exist_ok=True)
        f = open(self.test_dir + '/script4.py', 'w')
        f.write("print('Hello from script4')")
        f.close()
        f = open(self.test_dir + '/script1.py', 'w')
        f.write("import time\ntime.sleep(20)\nprint('waiting')")
        f.close()
        f = open(self.test_dir + '/script2.py', 'w')
        f.close()
        f = open(self.test_dir + '/script3.py', 'w')
        f.write('invalid python code')
        f.close()
        self.temp_dir = 'testdir_task_func/temp_dir'
        os.makedirs(self.temp_dir, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_case_1(self):
        result = task_func('/path/to/non_existent_script.py', self.temp_dir)
        self.assertEqual(result, 'Script execution failed!')
        self.assertEqual(os.path.exists(self.temp_dir + '/non_existent_script.py'), False)

    def test_case_2(self):
        result = task_func(self.test_dir + '/script3.py', self.temp_dir)
        self.assertEqual(result, 'Script execution failed!')
        self.assertEqual(os.path.exists(self.temp_dir + '/script3.py'), True)

    def test_case_3(self):
        result = task_func(self.test_dir + '/script4.py', self.temp_dir)
        self.assertEqual(result, 'Script executed successfully!')
        self.assertEqual(os.path.exists(self.temp_dir + '/script4.py'), True)
