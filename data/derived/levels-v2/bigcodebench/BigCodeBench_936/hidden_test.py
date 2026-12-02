from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from matplotlib.axes import Axes
class TestCases(unittest.TestCase):
    
    def test_case_1(self):
        ax = task_func('abc')
        self.assertIsInstance(ax, Axes, "The returned object is not an instance of Axes.")
        self.assertEqual(ax.patches[0].get_height(), 1, "The height of the first bar should be 1.")
        self.assertEqual(ax.patches[1].get_height(), 2, "The height of the second bar should be 2.")
        self.assertEqual(ax.patches[2].get_height(), 3, "The height of the third bar should be 3.")
    
    def test_case_2(self):
        ax = task_func('xyz')
        self.assertIsInstance(ax, Axes, "The returned object is not an instance of Axes.")
        self.assertEqual(ax.patches[0].get_height(), 24, "The height of the first bar should be 24.")
        self.assertEqual(ax.patches[1].get_height(), 25, "The height of the second bar should be 25.")
        self.assertEqual(ax.patches[2].get_height(), 26, "The height of the third bar should be 26.")
        
    def test_case_3(self):
        ax = task_func('ace')
        self.assertIsInstance(ax, Axes, "The returned object is not an instance of Axes.")
        self.assertEqual(ax.patches[0].get_height(), 1, "The height of the first bar should be 1.")
        self.assertEqual(ax.patches[1].get_height(), 3, "The height of the second bar should be 3.")
        self.assertEqual(ax.patches[2].get_height(), 5, "The height of the third bar should be 5.")
        
    def test_case_4(self):
        ax = task_func('bd')
        self.assertIsInstance(ax, Axes, "The returned object is not an instance of Axes.")
        self.assertEqual(ax.patches[0].get_height(), 2, "The height of the first bar should be 2.")
        self.assertEqual(ax.patches[1].get_height(), 4, "The height of the second bar should be 4.")
        
    def test_case_5(self):
        with self.assertRaises(ValueError):
            task_func('a1b')
