from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
class TestCases(unittest.TestCase):
    def setUp(self):
        self.test_data = {'key': 'value'}
        self.filename = 'test_file.pkl'
    def tearDown(self):
        # Remove the file after the test
        if os.path.exists(self.filename):
            os.remove(self.filename)
    def test_serialization_success(self):
        # Test successful serialization
        self.assertTrue(task_func(self.filename, self.test_data))
        # Verify the file exists
        self.assertTrue(os.path.exists(self.filename))
    def test_serialization_readback(self):
        # Test if the serialized then deserialized data matches the original data
        task_func(self.filename, self.test_data)
        with open(self.filename, 'rb') as f:
            data_readback = pickle.load(f)
        self.assertEqual(self.test_data, data_readback)
    def test_serialization_failure(self):
        # Test failure due to an invalid filename (e.g., directory does not exist)
        result = task_func('/non/existent/path/' + self.filename, self.test_data)
        self.assertFalse(result)
import unittest
