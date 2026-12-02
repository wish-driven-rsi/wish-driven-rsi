from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        random.seed(1)
        obj_list = [Object(value=i) for i in range(10)]
        ax = task_func(obj_list, 'value')
        self.assertIsInstance(ax, plt.Axes, 'Returned object is not a valid Axes object.')
        self.assertEqual(ax.get_title(), 'Histogram of attribute values', 'Histogram title is incorrect.')
        self.assertEqual(ax.get_xlabel(), 'Attribute Value', 'X-axis label is incorrect.')
        self.assertEqual(ax.get_ylabel(), 'Count', 'Y-axis label is incorrect.')
        self.assertEqual(sum([p.get_height() for p in ax.patches]), len(obj_list), 'Histogram data points do not match input list size.')

    def test_case_2(self):
        random.seed(2)
        obj_list = [Object() for _ in range(100)]
        ax = task_func(obj_list, 'value', seed=77)
        self.assertIsInstance(ax, plt.Axes, 'Returned object is not a valid Axes object.')
        self.assertEqual(ax.get_title(), 'Histogram of attribute values', 'Histogram title is incorrect.')
        self.assertEqual(ax.get_xlabel(), 'Attribute Value', 'X-axis label is incorrect.')
        self.assertEqual(ax.get_ylabel(), 'Count', 'Y-axis label is incorrect.')
        self.assertEqual(sum([p.get_height() for p in ax.patches]), len(obj_list), 'Histogram data points do not match input list size.')
        self.assertAlmostEqual(ax.get_xlim()[0], -3.933336166652307, delta=0.1, msg='X-axis lower limit is incorrect.')

    def test_case_3(self):
        random.seed(3)
        obj_list = [Object(value=5) for _ in range(50)]
        ax = task_func(obj_list, 'value', seed=4)
        self.assertIsInstance(ax, plt.Axes, 'Returned object is not a valid Axes object.')
        self.assertEqual(ax.get_title(), 'Histogram of attribute values', 'Histogram title is incorrect.')
        self.assertEqual(ax.get_xlabel(), 'Attribute Value', 'X-axis label is incorrect.')
        self.assertEqual(ax.get_ylabel(), 'Count', 'Y-axis label is incorrect.')
        self.assertEqual(sum([p.get_height() for p in ax.patches]), len(obj_list), 'Histogram data points do not match input list size.')
