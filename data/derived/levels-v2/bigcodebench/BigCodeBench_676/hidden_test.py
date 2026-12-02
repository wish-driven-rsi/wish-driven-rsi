from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
class TestCases(unittest.TestCase):
    def setUp(self):
        random.seed(42)
    def test_case_1(self):
        df = pd.DataFrame({'team1': ['Team A', 'Team B', 'Team C', 'Team D', 'Team E'],
                           'team2': ['Team B', 'Team C', 'Team D', 'Team E', 'Team A'],
                            'score1': [1, 2, 3, 4, 5],
                            'score2': [2, 3, 4, 5, 6]})
        df = task_func(df)
        self.assertTrue('winner' in df.columns)
        self.assertTrue(df['winner'].equals(pd.Series(['Team B', 'Team C', 'Team D', 'Team E', 'Team A'])))
    def test_case_2(self):
        df = pd.DataFrame({'team1': ['Team C', 'Team D', 'Team E', 'Team A', 'Team B'],
                           'team2': ['Team D', 'Team E', 'Team A', 'Team B', 'Team C'],
                           'score1': [99, 99, 99, 99, 99],
                           'score2': [99, 99, 99, 99, 99]})
        df = task_func(df)
        self.assertTrue('winner' in df.columns)
        self.assertTrue(df['winner'].equals(pd.Series(['Team C', 'Team D', 'Team A', 'Team A', 'Team B'])))
    def test_case_3(self):
        df = pd.DataFrame({'team1': ['Team A', 'Team B', 'Team C', 'Team D', 'Team E'],
                            'team2': ['Team B', 'Team C', 'Team D', 'Team E', 'Team A'],
                             'score1': [0, 0, 0, 0, 0],
                             'score2': [0, 0, 0, 0, 0]})
        df = task_func(df)
        self.assertTrue('winner' in df.columns)
        self.assertTrue(df['winner'].equals(pd.Series(['Team A', 'Team B', 'Team D', 'Team D', 'Team E'])))
    
    def test_case_4(self):
        df = pd.DataFrame({'team1': ['Team A', 'Team B', 'Team C', 'Team D', 'Team E'],
                            'team2': ['Team B', 'Team C', 'Team D', 'Team E', 'Team A'],
                             'score1': [10, 9, 8, 7, 6],
                             'score2': [9, 8, 7, 6, 5]})
        df = task_func(df)
        self.assertTrue('winner' in df.columns)
        self.assertTrue(df['winner'].equals(pd.Series(['Team A', 'Team B', 'Team C', 'Team D', 'Team E'])))
    
    def test_case_5(self):
        df = pd.DataFrame({'team1': ['Team A', 'Team B', 'Team C', 'Team D', 'Team E'],
                            'team2': ['Team B', 'Team C', 'Team D', 'Team E', 'Team A'],
                             'score1': [10, 9, 8, 7, 6],
                             'score2': [11, 12, 13, 14, 15]})
        df = task_func(df)
        self.assertTrue('winner' in df.columns)
        self.assertTrue(df['winner'].equals(pd.Series(['Team B', 'Team C', 'Team D', 'Team E', 'Team A'])))
