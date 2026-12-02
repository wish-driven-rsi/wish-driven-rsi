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
        rows, columns = 5, 3
        df = task_func(rows, columns)
        self.assertEqual(df.shape, (rows, columns), "DataFrame should have the specified dimensions.")
    def test_dataframe_data_types(self):
        """Test that each column in the DataFrame has data of the correct type and validates mixed data types."""
        df = task_func(5, 5)
        for col in df.columns:
            values = df[col]
            unique_types = set(type(v) for v in values)
            self.assertTrue(len(unique_types) <= 2, "Each column should contain no more than two distinct data types.")
    def test_dataframe_size(self):
        """Test that the DataFrame has the correct dimensions."""
        rows, columns = 5, 4
        df = task_func(rows, columns)
        self.assertEqual(df.shape, (rows, columns), "DataFrame should have the specified dimensions.")
    def test_column_names(self):
        """Test that the column names are correctly formatted."""
        columns = 3
        df = task_func(5, columns)
        expected_columns = ['col' + str(i) for i in range(columns)]
        self.assertListEqual(list(df.columns), expected_columns, "Column names are not formatted correctly.")
    def test_collection_sizes(self):
        """Test the size constraints of collections like lists, tuples, dicts, and sets."""
        df = task_func(10, 10)
        for col in df.columns:
            if isinstance(df[col][0], (list, tuple, set, dict)):
                if isinstance(df[col][0], dict):
                    sizes = [len(v.keys()) for v in df[col]]
                else:
                    sizes = [len(v) for v in df[col]]
                self.assertTrue(all(1 <= s <= 5 for s in sizes), f"Sizes in column {col} should be between 1 and 5.")
