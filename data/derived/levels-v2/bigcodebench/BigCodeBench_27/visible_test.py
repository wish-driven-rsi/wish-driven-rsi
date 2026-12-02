from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import json
import base64
from datetime import datetime

class TestCases(unittest.TestCase):

    def test_task_func_basic(self):
        """Test the task_func function with a basic dictionary."""
        data = {'name': 'John', 'age': 30, 'city': 'New York'}
        encoded_data = task_func(data)
        decoded_data = json.loads(base64.b64decode(encoded_data).decode('ascii'))
        self.assertEqual(data['name'], decoded_data['name'])
        self.assertEqual(data['age'], decoded_data['age'])
        self.assertEqual(data['city'], decoded_data['city'])
        self.assertIn('timestamp', decoded_data)
        self.assertIsInstance(datetime.strptime(decoded_data['timestamp'], '%Y-%m-%d %H:%M:%S'), datetime)

    def test_task_func_empty(self):
        """Test the task_func function with an empty dictionary."""
        data = {}
        encoded_data = task_func(data)
        decoded_data = json.loads(base64.b64decode(encoded_data).decode('ascii'))
        self.assertEqual(len(decoded_data), 1)
        self.assertIn('timestamp', decoded_data)
        self.assertIsInstance(datetime.strptime(decoded_data['timestamp'], '%Y-%m-%d %H:%M:%S'), datetime)

    def test_task_func_nested(self):
        """Test the task_func function with a nested dictionary."""
        data = {'user': {'name': 'John', 'age': 30}, 'location': {'city': 'New York', 'country': 'USA'}}
        encoded_data = task_func(data)
        decoded_data = json.loads(base64.b64decode(encoded_data).decode('ascii'))
        self.assertEqual(data['user'], decoded_data['user'])
        self.assertEqual(data['location'], decoded_data['location'])
        self.assertIn('timestamp', decoded_data)
        self.assertIsInstance(datetime.strptime(decoded_data['timestamp'], '%Y-%m-%d %H:%M:%S'), datetime)
