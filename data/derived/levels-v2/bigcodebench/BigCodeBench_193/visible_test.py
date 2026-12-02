from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest

class TestCases(unittest.TestCase):

    def setUp(self):
        """Setup a predictable random seed for numpy to ensure deterministic tests."""
        np.random.seed(42)

    def test_dataframe_dimensions(self):
        """Test the generated DataFrame has the correct dimensions."""
        rows, columns = (5, 3)
        df = task_func(rows, columns)
        self.assertEqual(df.shape, (rows, columns), 'DataFrame should have the specified dimensions.')

    def test_dataframe_data_types(self):
        """Test that each column in the DataFrame has data of the correct type and validates mixed data types."""
        df = task_func(5, 5)
        for col in df.columns:
            values = df[col]
            unique_types = set((type(v) for v in values))
            self.assertTrue(len(unique_types) <= 2, 'Each column should contain no more than two distinct data types.')

    def test_dataframe_size(self):
        """Test that the DataFrame has the correct dimensions."""
        rows, columns = (5, 4)
        df = task_func(rows, columns)
        self.assertEqual(df.shape, (rows, columns), 'DataFrame should have the specified dimensions.')
