from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from unittest.mock import MagicMock, patch
class TestCases(unittest.TestCase):
    def setUp(self):
        # Mock random.random to return a fixed sequence of numbers
        self.random_sequence = [0.6, 0.4, 0.8, 0.2, 0.5]
        self.random_mock = MagicMock(side_effect=self.random_sequence)
    @patch('matplotlib.pyplot.show')
    def test_plotting_mocked(self, mock_show):
        """ Test that the function calls plt.show(). """
        with patch('random.random', self.random_mock):
            _ = task_func(5, 0.5)
            mock_show.assert_called_once()
    def test_return_types(self):
        """ Test that the function returns a list and an int. """
        greater_avg, count = task_func(10, 0.5)
        self.assertIsInstance(greater_avg, list)
        self.assertIsInstance(count, int)
    def test_number_of_elements(self):
        """Check if the list contains only numbers greater than the average."""
        with patch('random.random', self.random_mock):
            greater_avg, _ = task_func(5, 0.5)
            self.assertEqual(len(greater_avg), 2)
    def test_count_greater_than_or_equal_value(self):
        """Verify the count includes numbers greater than or equal to the value."""
        with patch('random.random', self.random_mock):
            _, count = task_func(5, 0.5)
            self.assertEqual(count, 2)
    def test_empty_case(self):
        """Test the function's behavior with n=0."""
        greater_avg, count = task_func(0, 0.5)
        self.assertEqual((greater_avg, count), ([], 0))
