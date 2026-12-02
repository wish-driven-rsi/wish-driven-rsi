from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import doctest
class TestCases(unittest.TestCase):
    def test_case_1(self):
        docs = ['This is the first document.', 'This document is the second document.']
        tfidf = task_func(docs)
        self.assertTrue(isinstance(tfidf, pd.DataFrame))
        self.assertEqual(tfidf.shape[0], 2)
        self.assertIn('first', tfidf.columns)
        self.assertIn('second', tfidf.columns)
        self.assertNotIn('third', tfidf.columns)
    def test_case_2(self):
        docs = ['And this is the third one.', 'Is this the first document?']
        tfidf = task_func(docs)
        self.assertTrue(isinstance(tfidf, pd.DataFrame))
        self.assertEqual(tfidf.shape[0], 2)
        self.assertIn('first', tfidf.columns)
        self.assertNotIn('second', tfidf.columns)
        self.assertIn('third', tfidf.columns)
    def test_case_3(self):
        docs = ['Hello world!', 'Machine learning is fun.']
        tfidf = task_func(docs)
        self.assertTrue(isinstance(tfidf, pd.DataFrame))
        self.assertEqual(tfidf.shape[0], 2)
        self.assertIn('hello', tfidf.columns)
        self.assertIn('world', tfidf.columns)
        self.assertIn('machine', tfidf.columns)
    def test_case_4(self):
        docs = ['Natural Language Processing.', 'Deep learning and neural networks.']
        tfidf = task_func(docs)
        self.assertTrue(isinstance(tfidf, pd.DataFrame))
        self.assertEqual(tfidf.shape[0], 2)
        self.assertIn('natural', tfidf.columns)
        self.assertIn('processing', tfidf.columns)
        self.assertIn('deep', tfidf.columns)
    def test_case_5(self):
        docs = ['Data science is a field.', 'It involves statistics and algorithms.']
        tfidf = task_func(docs)
        self.assertTrue(isinstance(tfidf, pd.DataFrame))
        self.assertEqual(tfidf.shape[0], 2)
        self.assertIn('data', tfidf.columns)
        self.assertIn('science', tfidf.columns)
        self.assertIn('statistics', tfidf.columns)
