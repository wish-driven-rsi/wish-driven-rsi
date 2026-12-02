from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import pandas as pd
import os

class TestCases(unittest.TestCase):

    def setUp(self):
        """Prepare environment and variables for tests."""
        self.df_sample = pd.DataFrame({'Title': ['How to code?', 'What is Python?', 'The art of programming', 'How to cook?', 'What is life?'], 'Content': ['This is a tutorial about coding...', 'Python is a programming language...', 'Programming is an art...', 'This is a cooking tutorial...', 'Life is complicated...']})
        os.environ['OMP_NUM_THREADS'] = '1'

    def tearDown(self):
        """Clean up after tests."""
        os.environ.pop('OMP_NUM_THREADS', None)

    def test_vectorizer_and_clustering(self):
        """Test if the vectorization and clustering are setting up as expected, without mocking."""
        cluster_labels = task_func(self.df_sample)
        self.assertIn(set(cluster_labels), [{0, 1}])
        self.assertEqual(len(cluster_labels), 4, 'Expected 4 cluster labels.')

    def test_no_matching_articles(self):
        """Test the function with a DataFrame that has no titles containing 'how' or 'what'."""
        df_no_matches = pd.DataFrame({'Title': ['Understanding AI', 'Introduction to Machine Learning'], 'Content': ['AI is a broad field.', 'Machine learning is a subset of AI.']})
        cluster_labels = task_func(df_no_matches)
        self.assertEqual(len(cluster_labels), 0, 'Expected no cluster labels for DataFrame without matching titles.')

    def test_empty_dataframe(self):
        """Test the function with an empty DataFrame."""
        df_empty = pd.DataFrame(columns=['Title', 'Content'])
        cluster_labels = task_func(df_empty)
        self.assertEqual(len(cluster_labels), 0, 'Expected no cluster labels for an empty DataFrame.')
