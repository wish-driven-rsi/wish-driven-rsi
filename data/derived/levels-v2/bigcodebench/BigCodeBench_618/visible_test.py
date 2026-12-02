from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import matplotlib

class TestCases(unittest.TestCase):

    def test_case_1(self):
        df, plots = task_func(5, 3)
        self.assertEqual(df.shape, (5, 3))
        self.assertListEqual(list(df.columns), ['Team', 'Goals', 'Penalty Cost'])
        self.assertTrue((df['Goals'] <= 5).all())
        self.assertTrue((df['Penalty Cost'] <= 3000).all())
        self.assertIsInstance(plots[0], matplotlib.axes.Axes)
        self.assertIsInstance(plots[1], matplotlib.axes.Axes)

    def test_case_2(self):
        df, plots = task_func(0, 5)
        self.assertTrue((df['Goals'] == 0).all())
        self.assertTrue((df['Penalty Cost'] <= 5000).all())

    def test_case_3(self):
        df, plots = task_func(10, 0)
        self.assertTrue((df['Penalty Cost'] == 0).all())
        self.assertTrue((df['Goals'] <= 10).all())
