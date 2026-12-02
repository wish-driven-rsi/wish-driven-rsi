from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import matplotlib.pyplot as plt
import tempfile
import os
import random
class TestCases(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        random.seed(0)
    def test_case_1(self):
        # Test default case - correct file was generated & correct removal
        numbers = list(range(10))
        loaded_fig = task_func(numbers)
        self.assertIsInstance(
            loaded_fig,
            type(plt.figure()),
            "Returned object is not a Matplotlib figure.",
        )
        self.assertFalse(os.path.exists("save.pkl"), "Pickle file was not deleted.")
    def test_case_2(self):
        # Test when saving intermediate file to specified location
        numbers = list(range(10))
        path = os.path.join(self.temp_dir.name, "default.pkl")
        loaded_fig = task_func(numbers, path)
        self.assertIsInstance(
            loaded_fig,
            type(plt.figure()),
            "Returned object is not a Matplotlib figure.",
        )
        self.assertFalse(os.path.exists(path), "Pickle file was not deleted.")
    def test_case_3(self):
        # Test with floats
        numbers = [random.random() for _ in range(10)]
        loaded_fig = task_func(numbers)
        self.assertIsInstance(
            loaded_fig,
            type(plt.figure()),
            "Returned object is not a Matplotlib figure.",
        )
        self.assertFalse(os.path.exists("save.pkl"), "Pickle file was not deleted.")
    def test_case_4(self):
        # Test with a mix of positive, negative, integer, and floating numbers
        numbers = [1, -1, 2.5, -2.5, 3, -3, 4.5, -4.5]
        loaded_fig = task_func(numbers)
        self.assertIsInstance(
            loaded_fig,
            type(plt.figure()),
            "Returned object is not a Matplotlib figure.",
        )
        self.assertFalse(os.path.exists("save.pkl"), "Pickle file was not deleted.")
    def test_case_5(self):
        # Test with an empty list
        numbers = []
        loaded_fig = task_func(numbers)
        self.assertIsInstance(
            loaded_fig,
            type(plt.figure()),
            "Returned object is not a Matplotlib figure.",
        )
        self.assertFalse(os.path.exists("save.pkl"), "Pickle file was not deleted.")
    def test_case_6(self):
        # Function should fail when there's invalid input
        with self.assertRaises(TypeError):
            task_func("123")
        with self.assertRaises(TypeError):
            task_func(["1", "2", "3"])
        with self.assertRaises(TypeError):
            task_func([None, None, None])
    def tearDown(self):
        plt.close("all")
        self.temp_dir.cleanup()
