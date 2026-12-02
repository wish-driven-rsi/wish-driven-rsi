from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import collections
import matplotlib.pyplot as plt
class TestCases(unittest.TestCase):
    def test_case_1(self):
        # Test basic case with one fruit
        data = [{"apple": 5}, {"apple": 7}, {"apple": 3}]
        sales, _ = task_func(data)
        expected_sales = {"apple": 15}
        self.assertDictEqual(sales, expected_sales)
    def test_case_2(self):
        # Test basic case with multiple fruits
        data = [
            {"apple": 10, "banana": 15, "cherry": 12, "date": 10},
            {"apple": 12, "banana": 20, "cherry": 14, "date": 9},
            {"apple": 15, "banana": 18, "cherry": 15, "date": 8},
            {"apple": 11, "banana": 17, "cherry": 13, "date": 7},
        ]
        sales, _ = task_func(data)
        expected_sales = {"apple": 48, "banana": 70, "cherry": 54, "date": 34}
        self.assertDictEqual(sales, expected_sales)
    def test_case_3(self):
        # Test basic case with one entry per fruit
        data = [{"apple": 1}, {"banana": 2}, {"cherry": 3}]
        sales, _ = task_func(data)
        expected_sales = {"apple": 1, "banana": 2, "cherry": 3}
        self.assertDictEqual(sales, expected_sales)
    def test_case_4(self):
        # Test zero quantities
        data = [
            {"apple": 0, "banana": 0},
            {"apple": 0, "banana": 0},
            {"apple": 0, "banana": 0},
        ]
        sales, _ = task_func(data)
        expected_sales = {"apple": 0, "banana": 0}
        self.assertDictEqual(sales, expected_sales)
    def test_case_5(self):
        # Test empty data
        data = []
        sales, _ = task_func(data)
        expected_sales = {}
        self.assertDictEqual(sales, expected_sales)
    def test_case_6(self):
        # Test missing fruit
        data = [{"apple": 10, "banana": 5}, {"banana": 15, "cherry": 7}, {"cherry": 3}]
        sales, _ = task_func(data)
        expected_sales = {"apple": 10, "banana": 20, "cherry": 10}
        self.assertDictEqual(sales, expected_sales)
    def test_case_7(self):
        # Test negative sales
        data = [{"apple": -10, "banana": 15}, {"apple": 12, "banana": -20}]
        with self.assertRaises(ValueError):
            task_func(data)
    def test_case_8(self):
        # Test large values
        data = [
            {"apple": 1000000, "banana": 500000},
            {"apple": 2000000, "banana": 1500000},
        ]
        sales, _ = task_func(data)
        expected_sales = {"apple": 3000000, "banana": 2000000}
        self.assertDictEqual(sales, expected_sales)
    def test_case_9(self):
        # Test visualization
        data = [{"apple": 10, "banana": 15}, {"banana": 5, "apple": 10}]
        _, plot = task_func(data)
        self.assertEqual(
            len(plot.patches), 2
        )  # Checking if the number of bars in the plot is correct
    def test_case_10(self):
        # Test non-string keys
        data = [{5: 10, "banana": 15}, {"banana": 5, 5: 10}]
        with self.assertRaises(TypeError):
            task_func(data)
    def test_case_11(self):
        # Test mixed types in sales
        data = [{"apple": 10.5, "banana": 15}, {"apple": 12, "banana": 20.5}]
        sales, _ = task_func(data)
        expected_sales = {"apple": 22.5, "banana": 35.5}
        self.assertDictEqual(sales, expected_sales)
    def tearDown(self):
        plt.close("all")
