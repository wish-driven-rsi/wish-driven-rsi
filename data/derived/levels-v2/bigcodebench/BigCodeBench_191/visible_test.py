from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from unittest.mock import patch

class TestCases(unittest.TestCase):

    def setUp(self):
        self.animals = ['Dog', 'Cat', 'Bird', 'Fish', 'Hamster']

    @patch('random.choice')
    @patch('scipy.stats.poisson')
    def test_typical_case(self, mock_poisson, mock_choice):
        """Test typical case with mock number of customers and sales."""
        mock_poisson.return_value.rvs.return_value = 100
        mock_choice.side_effect = lambda x: x[0]
        expected = {'Dog': 100, 'Cat': 0, 'Bird': 0, 'Fish': 0, 'Hamster': 0}
        result = task_func(self.animals, 100)
        self.assertEqual(result, expected)

    @patch('random.choice')
    @patch('scipy.stats.poisson')
    def test_zero_customers(self, mock_poisson, mock_choice):
        """Test the scenario where zero customers arrive."""
        mock_poisson.return_value.rvs.return_value = 0
        expected = {'Dog': 0, 'Cat': 0, 'Bird': 0, 'Fish': 0, 'Hamster': 0}
        result = task_func(self.animals, 0)
        self.assertEqual(result, expected)

    @patch('random.choice')
    @patch('scipy.stats.poisson')
    def test_large_number_of_customers(self, mock_poisson, mock_choice):
        """Test the function with a very large number of customers."""
        mock_poisson.return_value.rvs.return_value = 1000
        mock_choice.side_effect = lambda x: 'Dog'
        expected = {'Dog': 1000, 'Cat': 0, 'Bird': 0, 'Fish': 0, 'Hamster': 0}
        result = task_func(self.animals, 500)
        self.assertEqual(result, expected)
