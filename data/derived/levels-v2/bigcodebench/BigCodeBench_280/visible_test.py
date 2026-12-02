from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        signal = np.array([1.0, 1.0, 1.0, 1.0])
        transformed_signal, (ax1, ax2) = task_func(signal)
        self.assertTrue(all(transformed_signal == np.array([4.0, 0.0, 0.0, 0.0])))
        self.assertEqual(ax1.get_title(), 'Original Signal')
        self.assertEqual(ax2.get_title(), 'Transformed Signal')

    def test_case_2(self):
        signal = np.sin(np.linspace(0, 2 * np.pi, 100))
        transformed_signal, (ax1, ax2) = task_func(signal, precision=3)
        self.assertTrue(np.isclose(transformed_signal[0], 0.0, atol=0.001))
        self.assertEqual(ax1.get_title(), 'Original Signal')
        self.assertEqual(ax2.get_title(), 'Transformed Signal')

    def test_case_3(self):
        signal = np.random.rand(50)
        transformed_signal, (ax1, ax2) = task_func(signal, precision=4)
        self.assertEqual(ax1.get_title(), 'Original Signal')
        self.assertEqual(ax2.get_title(), 'Transformed Signal')
