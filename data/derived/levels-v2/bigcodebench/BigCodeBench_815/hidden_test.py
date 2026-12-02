from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from faker import Faker
import numpy as np
import pandas as pd
fake = Faker()
class TestCases(unittest.TestCase):
    def setUp(self):
        self.student_ids = range(1, 6)
        self.students_sample = list(np.random.choice(self.student_ids, 50, replace=True))
        self.scores = {
            'Student': self.students_sample, 
            'Score': list(np.random.randint(50, 101, size=50))
        }
    def test_case_1(self):
        student_id = self.students_sample[0]
        scores_df = pd.DataFrame(self.scores)
        expected_avg = scores_df[scores_df['Student'] == student_id]['Score'].mean()
        expected_std = scores_df[scores_df['Student'] == student_id]['Score'].std()
        res, df = task_func(self.scores, student_id)
        avg, std = res
        self.assertIsInstance(res, np.ndarray)
        self.assertAlmostEqual(expected_avg, avg, places=2)
        self.assertAlmostEqual(expected_std, std, places=2)
        pd.testing.assert_frame_equal(pd.DataFrame(self.scores), df)
    def test_case_2(self):
        student_id = max(self.student_ids) + 1
        with self.assertRaises(ValueError):
            task_func(self.scores, student_id)
    def test_case_3(self):
        empty_df = dict.fromkeys(['Student', 'Score'])
        student_id = fake.random_int(min=1, max=100)
        with self.assertRaises(ValueError):
            task_func(empty_df, student_id)
    def test_case_4(self):
        scores = {
            'Student': list(self.student_ids), 
            'Score': [100] * len(self.student_ids)
        }
        student_id = self.student_ids[3]
        res, df = task_func(scores, student_id)
        avg, std = res
        self.assertIsInstance(res, np.ndarray)
        self.assertEqual(avg, 100.0)
        self.assertTrue(np.isnan(std))
        pd.testing.assert_frame_equal(pd.DataFrame(scores), df)
    def test_case_5(self):
        scores = {
            'Student': list(self.student_ids) * 10, 
            'Score': list(np.random.randint(50, 101, size=len(self.student_ids)*10))
        }
        student_id = self.student_ids[4]
        scores_df = pd.DataFrame(scores)
        expected_avg = scores_df[scores_df['Student'] == student_id]['Score'].mean()
        expected_std = scores_df[scores_df['Student'] == student_id]['Score'].std()
        res, df = task_func(scores, student_id)
        avg, std = res
        self.assertAlmostEqual(expected_avg, avg, places=2)
        self.assertAlmostEqual(expected_std, std, places=2)
        pd.testing.assert_frame_equal(pd.DataFrame(scores), df)
