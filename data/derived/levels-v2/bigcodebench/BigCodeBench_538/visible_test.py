from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import sqlite3
import os
import matplotlib.pyplot as plt
import tempfile

class TestCases(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_db_path = os.path.join(self.temp_dir.name, 'test.db')
        self.another_test_db_path = os.path.join(self.temp_dir.name, 'another_test.db')
        self.nonexistent_db_path = os.path.join(self.temp_dir.name, 'nonexistent.db')
        with sqlite3.connect(self.test_db_path) as conn:
            cur = conn.cursor()
            cur.execute('CREATE TABLE People (id INTEGER PRIMARY KEY, name TEXT, age INTEGER, height REAL)')
            self.data = [('Alice', 25, 5.5), ('Bob', 30, 6.0), ('Charlie', 35, 5.8), ('David', 40, 6.2), ('Eve', 45, 5.9), ('Frank', 50, 5.6)]
            cur.executemany('INSERT INTO People (name, age, height) VALUES (?, ?, ?)', self.data)
        with sqlite3.connect(self.another_test_db_path) as conn:
            cur = conn.cursor()
            cur.execute('CREATE TABLE Animals (id INTEGER PRIMARY KEY, name TEXT, lifespan INTEGER, weight REAL)')
            animal_data = [('Dog', 13, 30.0), ('Cat', 15, 4.5), ('Elephant', 70, 6000.0), ('Dolphin', 20, 150.0)]
            cur.executemany('INSERT INTO Animals (name, lifespan, weight) VALUES (?, ?, ?)', animal_data)

    def tearDown(self):
        self.temp_dir.cleanup()
        plt.close('all')

    def test_case_1(self):
        ax = task_func(self.test_db_path, 'People')
        self.assertEqual(ax.get_xlabel(), 'age')
        self.assertEqual(ax.get_ylabel(), 'height')
        self.assertEqual(len(ax.collections[0].get_offsets()), 6)

    def test_case_2(self):
        with self.assertRaises(Exception):
            task_func(self.test_db_path, 'NonExistentTable')

    def test_case_3(self):
        with self.assertRaises(Exception):
            task_func(self.nonexistent_db_path, 'People')
