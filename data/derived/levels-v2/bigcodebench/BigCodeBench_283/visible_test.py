from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest
import tempfile

class TestCases(unittest.TestCase):

    def setUp(self):
        self.mock_data_directory = tempfile.mkdtemp()
        mock_data = [{'name': 'John', 'city': 'New York'}, {'name': 'Jane', 'city': 'Los Angeles'}, {'name': 'John', 'city': 'New York'}, {'name': 'Alice', 'city': 'Chicago'}, {'name': 'Bob', 'city': 'New York'}, {'name': 'Alice', 'city': 'Chicago'}, {'name': 'Alice', 'city': 'Chicago'}, {'city': 'Los Angeles'}, {'city': 'Chicago'}, {'city': 'New York'}, {'city': 'New York'}, {'city': 'New York'}]
        for i, data in enumerate(mock_data):
            with open(f'{self.mock_data_directory}/{i}.json', 'w') as file:
                json.dump(data, file)

    def test_case_1(self):
        result = task_func(self.mock_data_directory, 'name')
        expected_counts = []
        for filename in os.listdir(self.mock_data_directory):
            if filename.endswith('.json'):
                with open(os.path.join(self.mock_data_directory, filename), 'r') as file:
                    data = json.load(file)
                    if 'name' in data:
                        expected_counts.append(data['name'])
        expected_result = dict(Counter(expected_counts))
        self.assertDictEqual(result, expected_result)

    def test_case_2(self):
        result = task_func(self.mock_data_directory, 'non_existent_key')
        self.assertDictEqual(result, {})

    def test_case_3(self):
        result = task_func(self.mock_data_directory, 'city')
        expected_counts = []
        for filename in os.listdir(self.mock_data_directory):
            if filename.endswith('.json'):
                with open(os.path.join(self.mock_data_directory, filename), 'r') as file:
                    data = json.load(file)
                    if 'city' in data:
                        expected_counts.append(data['city'])
        expected_result = dict(Counter(expected_counts))
        self.assertDictEqual(result, expected_result)
