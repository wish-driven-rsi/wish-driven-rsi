from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest
class TestCases(unittest.TestCase):
    def test_case_1(self):
        # Test with a constant signal
        signal = np.array([1.0, 1.0, 1.0, 1.0])
        transformed_signal, (ax1, ax2) = task_func(signal)
        
        # Assert transformed signal
        self.assertTrue(all(transformed_signal == np.array([4.0, 0.0, 0.0, 0.0])))
        
        # Assert plot titles
        self.assertEqual(ax1.get_title(), 'Original Signal')
        self.assertEqual(ax2.get_title(), 'Transformed Signal')
    
    def test_case_2(self):
        # Test with a sine wave signal
        signal = np.sin(np.linspace(0, 2 * np.pi, 100))
        transformed_signal, (ax1, ax2) = task_func(signal, precision=3)
        
        # Assert transformed signal values (checking just the first few)
        self.assertTrue(np.isclose(transformed_signal[0], 0.0, atol=1e-3))
        
        # Assert plot titles
        self.assertEqual(ax1.get_title(), 'Original Signal')
        self.assertEqual(ax2.get_title(), 'Transformed Signal')
    
    def test_case_3(self):
        # Test with a random signal
        signal = np.random.rand(50)
        transformed_signal, (ax1, ax2) = task_func(signal, precision=4)
        
        # Assert plot titles
        self.assertEqual(ax1.get_title(), 'Original Signal')
        self.assertEqual(ax2.get_title(), 'Transformed Signal')
    
    def test_case_4(self):
        # Test with a short signal
        signal = np.array([0., 1., 0., -1.])
        transformed_signal, (ax1, ax2) = task_func(signal, precision=1)
        
        # Assert transformed signal
        self.assertTrue(all(transformed_signal == np.array([-0.-0.j, 0.-2.j, 0.-0.j, 0.+2.j])))
        
        # Assert plot titles
        self.assertEqual(ax1.get_title(), 'Original Signal')
        self.assertEqual(ax2.get_title(), 'Transformed Signal')
    
    def test_case_5(self):
        # Test with a complex signal
        signal = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j])
        transformed_signal, (ax1, ax2) = task_func(signal, precision=2)
        
        # Assert plot titles
        self.assertEqual(ax1.get_title(), 'Original Signal')
        self.assertEqual(ax2.get_title(), 'Transformed Signal')
