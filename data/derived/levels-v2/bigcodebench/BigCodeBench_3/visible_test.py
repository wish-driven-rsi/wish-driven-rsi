from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest

class TestCases(unittest.TestCase):

    def setUp(self):
        self.letters = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z']

    def test_case_1(self):
        mean_dict = task_func(self.letters)
        self.assertIsInstance(mean_dict, dict)

    def test_case_2(self):
        mean_dict = task_func(self.letters)
        self.assertTrue(all((letter in mean_dict for letter in self.letters)))

    def test_case_3(self):
        mean_dict = task_func(self.letters)
        self.assertTrue(all((isinstance(val, float) for val in mean_dict.values())))
