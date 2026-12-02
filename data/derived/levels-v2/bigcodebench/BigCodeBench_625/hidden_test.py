from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
class TestCases(unittest.TestCase):
    def test_case_1(self):
        test_input = ['New York', 'London', 'Beijing']
        pop_data = task_func(test_input)
        self.assertIsInstance(pop_data, pd.DataFrame)
        self.assertEqual(list(pop_data['City']), test_input)
        self.assertTrue(all(pop_data['Population'] % 1000 == 0))
    def test_case_2(self):
        test_input = ['Tokyo', 'Sydney']
        pop_data = task_func(test_input)
        self.assertIsInstance(pop_data, pd.DataFrame)
        self.assertEqual(list(pop_data['City']), test_input)
        self.assertTrue(all(pop_data['Population'] % 1000 == 0))
    def test_case_3(self):
        test_input = ['Beijing']
        pop_data = task_func(test_input)
        self.assertIsInstance(pop_data, pd.DataFrame)
        self.assertEqual(list(pop_data['City']), test_input)
        self.assertTrue(all(pop_data['Population'] % 1000 == 0))
    def test_case_4(self):
        test_input = ['New York', 'London', 'Beijing', 'Tokyo']
        pop_data = task_func(test_input)
        self.assertIsInstance(pop_data, pd.DataFrame)
        self.assertEqual(list(pop_data['City']), test_input)
        self.assertTrue(all(pop_data['Population'] % 1000 == 0))
        
    def test_case_5(self):
        test_input = ['New York', 'London', 'Beijing', 'Tokyo', 'Sydney']
        pop_data = task_func(test_input)
        self.assertIsInstance(pop_data, pd.DataFrame)
        self.assertEqual(list(pop_data['City']), test_input)
        self.assertTrue(all(pop_data['Population'] % 1000 == 0))
