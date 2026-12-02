from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        d, data, _ = task_func({'key1': 10, 'key2': 20}, 'newkey', '25', n=500)
        self.assertIn('newkey', d)
        self.assertEqual(int(d['newkey']), 25)
        self.assertEqual(len(data), 500)

    def test_case_2(self):
        d, data, _ = task_func({}, 'firstkey', '15', n=300)
        self.assertIn('firstkey', d)
        self.assertEqual(int(d['firstkey']), 15)
        self.assertEqual(len(data), 300)

    def test_case_3(self):
        d, data, ax = task_func({'a': 5}, 'b', '10', n=1000)
        self.assertIn('b', d)
        self.assertEqual(int(d['b']), 10)
        self.assertEqual(len(data), 1000)
        self.assertEqual(len(ax.patches), 30)
        self.assertAlmostEqual(ax.get_xlim()[1], 40.5, places=1)
        self.assertAlmostEqual(ax.get_ylim()[1], 0.05, places=1)
