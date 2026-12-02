from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest
from matplotlib.axes import Axes

class TestCases(unittest.TestCase):

    def test_case_1(self):
        data, ax = task_func()
        first_point = next(data)
        self.assertEqual(first_point, (0.0, 1.0))
        self.assertEqual(ax.get_title(), 'Exponential Function Plot')
        self.assertEqual(ax.get_xlabel(), 'x')
        self.assertEqual(ax.get_ylabel(), 'e^x')
        self.assertIsInstance(ax, Axes)

    def test_case_2(self):
        data, ax = task_func(11.4, 17.9, 0.2)
        self.assertIsInstance(ax, Axes)
        first_point = next(data)
        self.assertEqual(first_point, (11.4, math.exp(11.4)))

    def test_case_3(self):
        data, ax = task_func(9.6, 15.2, 0.3)
        self.assertIsInstance(ax, Axes)
        for point in data:
            pass
        self.assertAlmostEqual(point[0], 15.0, places=2)
        self.assertAlmostEqual(point[1], math.exp(15.0), places=2)
