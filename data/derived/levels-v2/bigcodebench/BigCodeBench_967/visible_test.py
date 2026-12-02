from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

class TestCases(unittest.TestCase):

    def tearDown(self):
        plt.close('all')

    def helper_assert_plot_attributes(self, func):
        ax = task_func(func)
        function_name = func.__name__
        legend_labels = ax.get_legend_handles_labels()[-1]
        self.assertIsInstance(ax, Axes)
        self.assertIn(function_name, legend_labels[0])
        self.assertIn(function_name, legend_labels[1])

    def test_case_1(self):
        ax = task_func(np.sin)
        self.helper_assert_plot_attributes(np.sin)

    def test_case_2(self):
        for func in [np.cos, np.exp]:
            ax = task_func(func)
            self.helper_assert_plot_attributes(func)

    def test_case_3(self):
        func = lambda x: x ** 2
        ax = task_func(func)
        self.helper_assert_plot_attributes(func)
