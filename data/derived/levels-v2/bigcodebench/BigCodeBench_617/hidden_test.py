from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
# Unit Tests
class TestCases(unittest.TestCase):
    def setUp(self):
        self.expected_columns = ['Team', 'Match Result', 'Goals', 'Penalty Cost']
    def test_dataframe_structure(self):
        """Test if the DataFrame contains the expected structure."""
        df = task_func(4, 2, rng_seed=1)
        self.assertListEqual(list(df.columns), self.expected_columns)
    def test_randomness_control(self):
        """Test if the rng_seed parameter controls randomness."""
        df1 = task_func(4, 2, rng_seed=42)
        df2 = task_func(4, 2, rng_seed=42)
        pd.testing.assert_frame_equal(df1, df2)
    def test_positive_goals_penalties(self):
        """Test for positive goals and penalties input."""
        df = task_func(5, 3, rng_seed=2)
        self.assertTrue((df['Goals'] >= 0).all() and (df['Goals'] <= 5).all())
        self.assertTrue((df['Penalty Cost'] % PENALTY_COST == 0).all())
    def test_zero_goals_penalties(self):
        """Test for zero goals and penalties."""
        df = task_func(0, 0, rng_seed=3)
        self.assertTrue((df['Goals'] == 0).all())
        self.assertTrue((df['Penalty Cost'] == 0).all())
    def test_no_teams(self):
        """Test function with no teams."""
        df = task_func(5, 3, rng_seed=4, teams=[])
        self.assertTrue(df.empty)
