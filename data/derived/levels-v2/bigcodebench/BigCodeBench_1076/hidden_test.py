from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
try:
    from zoneinfo import ZoneInfo
except ImportError:
    from pytz import timezone as ZoneInfo
# Test cases
class TestCases(unittest.TestCase):
    """Test cases for task_func"""
    def test_conversion_from_utc(self):
        """Test conversion from UTC to Eastern Standard Time."""
        time_strings = ["01/01/21 00:00:00.000", "01/01/21 12:00:00.000"]
        df = task_func(time_strings, "America/New_York")
        expected = ["31/12/20 19:00:00.000000", "01/01/21 07:00:00.000000"]
        self.assertEqual(list(df["Converted Time"]), expected)
    def test_conversion_from_non_utc(self):
        """Test conversion from Eastern Standard Time to India Standard Time."""
        time_strings = ["01/01/21 00:00:00.000", "01/01/21 12:00:00.000"]
        df = task_func(time_strings, "Asia/Kolkata")
        expected = ["01/01/21 05:30:00.000000", "01/01/21 17:30:00.000000"]
        self.assertEqual(list(df["Converted Time"]), expected)
    def test_empty_list(self):
        """Test empty list."""
        df = task_func([], "America/New_York")
        self.assertEqual(len(df), 0)
    def test_invalid_time_string(self):
        """Test invalid time string."""
        with self.assertRaises(ValueError):
            task_func(["invalid_time_string"], "America/New_York")
    def test_non_standard_time_format(self):
        """Test handling of non-standard time format."""
        time_strings = ["2021-01-01 00:00:00"]
        with self.assertRaises(ValueError):
            task_func(time_strings, "America/New_York")
