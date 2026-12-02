from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        input_data = [['Pizza', 'Burger'], ['Pizza', 'Coke'], ['Pasta', 'Coke']]
        ax = task_func(input_data)
        self.assertEqual(ax.get_title(), 'Menu Distribution')
        self.assertEqual(ax.get_xlabel(), 'Menu Items')
        self.assertEqual(ax.get_ylabel(), 'Frequency')
        for p in ax.patches:
            self.assertEqual(p.get_facecolor(), (0.0, 0.0, 1.0, 1.0))
            self.assertEqual(p.get_width(), 1.0)

    def test_case_2(self):
        input_data = [['Pizza', 'Burger'], ['Pizza', 'Coke'], ['Pasta', 'Coke']]
        ax = task_func(input_data, title='Custom Title', color='red', width=0.8)
        self.assertEqual(ax.get_title(), 'Custom Title')
        self.assertEqual(ax.get_xlabel(), 'Menu Items')
        self.assertEqual(ax.get_ylabel(), 'Frequency')
        for p in ax.patches:
            self.assertEqual(p.get_facecolor(), (1.0, 0.0, 0.0, 1.0))
            self.assertEqual(p.get_width(), 0.8)

    def test_case_3(self):
        input_data = [['Burger'], ['Pizza'], ['Pasta']]
        ax = task_func(input_data)
        bars = [p.get_height() for p in ax.patches]
        self.assertEqual(bars, [1, 1, 1])

    def tearDown(self):
        plt.close('all')
