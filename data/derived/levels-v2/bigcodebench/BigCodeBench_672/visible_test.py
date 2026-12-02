from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import os

class TestCases(unittest.TestCase):

    def base(self, filename, contents, expected):
        with open(filename, 'w') as file:
            file.write(contents)
        task_func(filename)
        with open(filename, 'r') as file:
            txt = file.read()
            self.assertEqual(txt, expected)
        os.remove(filename)

    def test_case_1(self):
        self.base('file.csv', 'a,b\nc,d\ne,f\ng,h\n', 'g,h\ne,f\nc,d\na,b\n')

    def test_case_2(self):
        self.base('file.csv', 'a,b,c\nd,e,f\ng,h,i\n', 'g,h,i\nd,e,f\na,b,c\n')

    def test_case_3(self):
        self.base('file.csv', 'a,b,c,d\ne,f,g,h\ni,j,k,l\n', 'i,j,k,l\ne,f,g,h\na,b,c,d\n')
