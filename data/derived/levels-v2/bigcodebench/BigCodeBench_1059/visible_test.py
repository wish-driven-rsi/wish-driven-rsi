from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import itertools
import pandas as pd
import random

class TestCases(unittest.TestCase):
    """Tests for `task_func`."""

    def test_basic_structure(self):
        """Test the basic structure of the table."""
        random.seed(0)
        table = task_func()
        self.assertEqual(len(table), len(PLANETS))
        self.assertEqual(list(table.columns), ELEMENTS)

    def test_pair_existence(self):
        """Test the existence of planet-element pairs."""
        random.seed(1)
        table = task_func()
        all_pairs = set((f'{p}:{e}' for p, e in itertools.product(PLANETS, ELEMENTS)))
        generated_pairs = set(table.values.flatten())
        self.assertEqual(all_pairs, generated_pairs)
        self.assertEqual(len(all_pairs), len(generated_pairs))

    def test_data_type(self):
        """Test the data type of the table and its elements."""
        random.seed(2)
        table = task_func()
        self.assertIsInstance(table, pd.DataFrame)
        self.assertTrue(all((isinstance(cell, str) for cell in table.values.flatten())))
