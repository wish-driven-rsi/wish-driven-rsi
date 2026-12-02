from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import sqlite3
import os
import tempfile

class TestCases(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_dir_path = self.temp_dir.name
        self.db_name = 'test_function.db'
        self.db_path = os.path.join(self.temp_dir_path, self.db_name)
        self.table_name = 'TestTable'
        self.random_seed = 42

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_case_1(self):
        num_entries = 5
        db_path = task_func(self.db_path, self.table_name, num_entries, random_seed=self.random_seed)
        self.assertTrue(os.path.exists(db_path))
        self.verify_db_content(num_entries)

    def test_case_2(self):
        num_entries = 0
        db_path = task_func(self.db_path, self.table_name, num_entries, random_seed=self.random_seed)
        self.assertTrue(os.path.exists(db_path))
        self.verify_db_content(num_entries)

    def test_case_3(self):
        num_entries = 1
        db_path = task_func(self.db_path, self.table_name, num_entries, random_seed=self.random_seed)
        self.assertTrue(os.path.exists(db_path))
        self.verify_db_content(num_entries)

    def verify_db_content(self, num_entries):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute(f'SELECT COUNT(*) FROM {self.table_name}')
        count = cur.fetchone()[0]
        self.assertEqual(count, num_entries)
        cur.execute(f'SELECT name, age, height FROM {self.table_name}')
        rows = cur.fetchall()
        for row in rows:
            self.assertIn(row[0], ['John', 'Jane', 'Steve', 'Emma', 'Liam', 'Olivia'])
            self.assertIn(row[1], list(range(18, 65)))
            self.assertIn(row[2], list(range(150, 200)))
