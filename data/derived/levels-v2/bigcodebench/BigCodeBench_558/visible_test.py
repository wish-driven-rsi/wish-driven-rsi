from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import matplotlib

class TestCases(unittest.TestCase):

    def test_standard_case(self):
        """Test the function with non-empty lists."""
        df, ax = task_func([1, 2, 3], [4, 5, 6])
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(df.shape, (3, 2))
        self.assertIsInstance(ax, matplotlib.axes.Axes)

    def test_empty_lists(self):
        """Test the function with empty lists."""
        df, ax = task_func([], [])
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(df.empty, True)
        self.assertIsInstance(ax, matplotlib.axes.Axes)

    def test_unequal_length_lists(self):
        """Test the function with lists of unequal length. Expecting an exception."""
        with self.assertRaises(ValueError):
            task_func([1, 2, 3], [4, 5])
