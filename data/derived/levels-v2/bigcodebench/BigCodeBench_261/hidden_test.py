from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import matplotlib.pyplot as plt
class TestCases(unittest.TestCase):
    def test_polar_plot(self):
        '''Test if the function plots on a polar plot.'''
        fig = plt.figure()
        ax = fig.add_subplot(111, polar=True)
        result_ax = task_func(ax, 1.0)
        self.assertIsInstance(result_ax, plt.PolarAxes)
        plt.close()
    def test_circle_radius(self):
        '''Test if the circle is drawn with the correct radius.'''
        fig = plt.figure()
        ax = fig.add_subplot(111, polar=True)
        radius = 2.0
        result_ax = task_func(ax, radius)
        for line in result_ax.get_lines():
            self.assertTrue(np.allclose(line.get_ydata(), radius))
        plt.close()
    def test_negative_radius(self):
        '''Test handling of negative radius.'''
        fig = plt.figure()
        ax = fig.add_subplot(111, polar=True)
        with self.assertRaises(ValueError):
            task_func(ax, -1.0)
        plt.close()
    def test_non_polar_plot(self):
        '''Test handling of non-polar plot input.'''
        fig = plt.figure()
        ax = fig.add_subplot(111)
        with self.assertRaises(TypeError):
            task_func(ax, 1.0)
        plt.close()
    def test_zero_radius(self):
        '''Test handling of zero radius.'''
        fig = plt.figure()
        ax = fig.add_subplot(111, polar=True)
        radius = 0.0
        result_ax = task_func(ax, radius)
        for line in result_ax.get_lines():
            self.assertTrue(np.allclose(line.get_ydata(), radius))
        plt.close()
