from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest

class TestCases(unittest.TestCase):

    def test_case_1(self):
        data = {'key1': 1, 'key2': 2, 'key3': 3}
        fft, ax = task_func(data)
        self.assertIn('a', data)
        self.assertIsInstance(fft, np.ndarray)
        self.assertEqual(ax.get_title(), 'FFT of the Signal')
        self.assertEqual(ax.get_xlabel(), 'Frequency [Hz]')
        self.assertEqual(ax.get_ylabel(), 'Frequency Spectrum Magnitude')

    def test_case_2(self):
        data = {'a': 5, 'b': 10}
        fft, ax = task_func(data)
        self.assertIn('a', data)
        self.assertIsInstance(fft, np.ndarray)
        self.assertEqual(ax.get_title(), 'FFT of the Signal')
        self.assertEqual(ax.get_xlabel(), 'Frequency [Hz]')
        self.assertEqual(ax.get_ylabel(), 'Frequency Spectrum Magnitude')

    def test_case_3(self):
        data = {}
        fft, ax = task_func(data)
        self.assertIn('a', data)
        self.assertIsInstance(fft, np.ndarray)
        self.assertEqual(ax.get_title(), 'FFT of the Signal')
        self.assertEqual(ax.get_xlabel(), 'Frequency [Hz]')
        self.assertEqual(ax.get_ylabel(), 'Frequency Spectrum Magnitude')
