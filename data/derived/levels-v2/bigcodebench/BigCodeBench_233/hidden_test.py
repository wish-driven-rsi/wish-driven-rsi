from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest
class TestCases(unittest.TestCase):
    def test_case_1(self):
        # Input 1: Simple list of objects with integer values from 0 to 9
        random.seed(1)
        obj_list = [Object(value=i) for i in range(10)]
        ax = task_func(obj_list, 'value')
        
        # Assertions
        self.assertIsInstance(ax, plt.Axes, "Returned object is not a valid Axes object.")
        self.assertEqual(ax.get_title(), 'Histogram of attribute values', "Histogram title is incorrect.")
        self.assertEqual(ax.get_xlabel(), 'Attribute Value', "X-axis label is incorrect.")
        self.assertEqual(ax.get_ylabel(), 'Count', "Y-axis label is incorrect.")
        self.assertEqual(sum([p.get_height() for p in ax.patches]), len(obj_list), "Histogram data points do not match input list size.")
    def test_case_2(self):
        # Input 2: List of objects with random Gaussian values
        random.seed(2)
        obj_list = [Object() for _ in range(100)]
        ax = task_func(obj_list, 'value', seed=77)
        
        # Assertions
        self.assertIsInstance(ax, plt.Axes, "Returned object is not a valid Axes object.")
        self.assertEqual(ax.get_title(), 'Histogram of attribute values', "Histogram title is incorrect.")
        self.assertEqual(ax.get_xlabel(), 'Attribute Value', "X-axis label is incorrect.")
        self.assertEqual(ax.get_ylabel(), 'Count', "Y-axis label is incorrect.")
        self.assertEqual(sum([p.get_height() for p in ax.patches]), len(obj_list), "Histogram data points do not match input list size.")
        # Check axis data
        self.assertAlmostEqual(ax.get_xlim()[0], -3.933336166652307, delta=0.1, msg="X-axis lower limit is incorrect.")
        
    def test_case_3(self):
        # Input 3: List of objects with fixed value
        random.seed(3)
        obj_list = [Object(value=5) for _ in range(50)]
        ax = task_func(obj_list, 'value', seed=4)
        
        # Assertions
        self.assertIsInstance(ax, plt.Axes, "Returned object is not a valid Axes object.")
        self.assertEqual(ax.get_title(), 'Histogram of attribute values', "Histogram title is incorrect.")
        self.assertEqual(ax.get_xlabel(), 'Attribute Value', "X-axis label is incorrect.")
        self.assertEqual(ax.get_ylabel(), 'Count', "Y-axis label is incorrect.")
        self.assertEqual(sum([p.get_height() for p in ax.patches]), len(obj_list), "Histogram data points do not match input list size.")
    def test_case_4(self):
        # Input 4: Empty list
        obj_list = []
        ax = task_func(obj_list, 'value')
        
        # Assertions
        self.assertIsInstance(ax, plt.Axes, "Returned object is not a valid Axes object.")
        self.assertEqual(ax.get_title(), 'Histogram of attribute values', "Histogram title is incorrect.")
        self.assertEqual(ax.get_xlabel(), 'Attribute Value', "X-axis label is incorrect.")
        self.assertEqual(ax.get_ylabel(), 'Count', "Y-axis label is incorrect.")
        self.assertEqual(sum([p.get_height() for p in ax.patches]), 0, "Histogram data points do not match input list size.")
        # Check axis data
        self.assertAlmostEqual(ax.get_xlim()[0], -0.05, msg="X-axis limits are incorrect.", delta=0.01)
        self.assertAlmostEqual(ax.get_xlim()[1], 1.05, msg="X-axis limits are incorrect.", delta=0.01)
        self.assertAlmostEqual(ax.get_ylim()[0], -0.05, msg="Y-axis limits are incorrect.", delta=0.01)
        self.assertAlmostEqual(ax.get_ylim()[1], 0.05, msg="Y-axis limits are incorrect.", delta=0.01)
    def test_case_5(self):
        # Input 5: Large list of objects
        random.seed(5)
        obj_list = [Object(value=random.gauss(0, 5)) for _ in range(1000)]
        ax = task_func(obj_list, 'value')
        
        # Assertions
        self.assertIsInstance(ax, plt.Axes, "Returned object is not a valid Axes object.")
        self.assertEqual(ax.get_title(), 'Histogram of attribute values', "Histogram title is incorrect.")
        self.assertEqual(ax.get_xlabel(), 'Attribute Value', "X-axis label is incorrect.")
        self.assertEqual(ax.get_ylabel(), 'Count', "Y-axis label is incorrect.")
        self.assertEqual(sum([p.get_height() for p in ax.patches]), len(obj_list), "Histogram data points do not match input list size.")
