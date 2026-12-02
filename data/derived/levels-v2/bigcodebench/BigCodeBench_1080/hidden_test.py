from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
class TestCases(unittest.TestCase):
    """Test cases for task_func"""
    def test_correctness(self):
        """Test correctness."""
        self.assertAlmostEqual(task_func("6,000"), 600, delta=10)
        self.assertAlmostEqual(task_func("7,000"), 700, delta=10)
    def test_input_formats(self):
        """Test input formats."""
        self.assertAlmostEqual(task_func("6,500"), 650, delta=10)
        self.assertAlmostEqual(task_func("6500"), 650, delta=10)
    def test_custom_data(self):
        """Test custom data."""
        custom_data = {
            "Area_String": ["10", "20", "30", "40", "50"],
            "Price": [1, 2, 3, 4, 5],
        }
        self.assertAlmostEqual(task_func("60", data=custom_data), 6, delta=0.1)
    def test_existing_area(self):
        """Test existing area."""
        self.assertAlmostEqual(task_func("5,000"), 500, delta=5)
    def test_large_area(self):
        """Test large area."""
        self.assertAlmostEqual(task_func("100,000"), 10000, delta=100)
