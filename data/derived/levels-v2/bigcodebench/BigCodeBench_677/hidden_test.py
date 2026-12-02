from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
class TestCases(unittest.TestCase):
    def test_case_1(self):
        df = pd.DataFrame({'var1': np.random.randn(10),
                           'var2': np.random.randn(10)})
        df = task_func(df)
        self.assertTrue('predicted' in df.columns)
        self.assertEqual(len(df), 10)
        self.assertEqual(len(df.columns), 3)
    def test_case_2(self):
        df = pd.DataFrame({'var1': [1, 2, 3, 4, 5],
                            'var2': [1, 2, 3, 4, 5]})
        df = task_func(df)
        self.assertTrue('predicted' in df.columns)
        self.assertEqual(len(df), 5)
        self.assertEqual(len(df.columns), 3)
        self.assertTrue(np.all(df['predicted'] == df['var2']))
    
    def test_case_3(self):
        df = pd.DataFrame({'var1': [1, 2, 3, 4, 5],
                            'var2': [5, 4, 3, 2, 1]})
        df = task_func(df)
        self.assertTrue('predicted' in df.columns)
        self.assertEqual(len(df), 5)
        self.assertEqual(len(df.columns), 3)
        self.assertTrue(np.all(df['predicted'] == df['var2']))
    def test_case_4(self):
        df = pd.DataFrame({'var1': [1, 2, 3, 4, 5],
                            'var2': [1, 1, 1, 1, 1]})
        df = task_func(df)
        self.assertTrue('predicted' in df.columns)
        self.assertEqual(len(df), 5)
        self.assertEqual(len(df.columns), 3)
        self.assertTrue(np.all(df['predicted'] == df['var2']))
    def test_case_5(self):
        df = pd.DataFrame({'var1': [0, 1, 2, 3, 4, 5],
                            'var2': [1, 1, 1, 1, 1, 1]})
        df = task_func(df)
        self.assertTrue('predicted' in df.columns)
        self.assertEqual(len(df), 6)
        self.assertEqual(len(df.columns), 3)
        self.assertTrue(np.all(df['predicted'] == df['var2']))
