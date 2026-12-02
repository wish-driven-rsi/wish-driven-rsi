from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from datetime import datetime

class TestCases(unittest.TestCase):

    def test_default_dates(self):
        result = task_func()
        self.assertIsInstance(result, list)
        self.assertTrue(all((isinstance(d, datetime) for d in result)))
        self.assertNotIn(datetime(2023, 1, 1), result)

    def test_custom_dates(self):
        start_date = datetime(2023, 1, 1)
        end_date = datetime(2023, 1, 3)
        result = task_func(start_date, end_date)
        self.assertEqual([datetime(2023, 1, 3)], result)

    def test_invalid_dates(self):
        with self.assertRaises(ValueError):
            task_func(end_date=datetime(2022, 12, 31))
