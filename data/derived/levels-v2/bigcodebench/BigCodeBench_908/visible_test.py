from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import shutil
import numpy as np

class TestCases(unittest.TestCase):

    def setUp(self):
        self.directory = 'task_func_data/'
        self.pattern = '^sales_data_\\d{4}.csv'
        os.makedirs(self.directory, exist_ok=True)
        data_2021 = pd.DataFrame({'Month': ['January', 'February', 'March'], 'Sales': [100, 150, 200]})
        data_2022 = pd.DataFrame({'Month': ['January', 'February', 'March'], 'Sales': [120, 130, 210]})
        data_2021.to_csv(self.directory + 'sales_data_2021.csv', index=False)
        data_2022.to_csv(self.directory + 'sales_data_2022.csv', index=False)

    def tearDown(self):
        shutil.rmtree(self.directory)

    def test_plots_generated(self):
        plots = task_func(self.directory, self.pattern)
        self.assertEqual(len(plots), 2, 'Should generate two plots for two CSV files')

    def test_plot_titles(self):
        plots = task_func(self.directory, self.pattern)
        expected_titles = ['sales_data_2022.csv', 'sales_data_2021.csv']
        plot_titles = [plot.get_title() for plot in plots]
        self.assertEqual(set(plot_titles), set(expected_titles), 'Plot titles should match the CSV filenames')

    def test_no_files_matched(self):
        plots = task_func(self.directory, '^no_match_\\d{4}.csv')
        self.assertEqual(len(plots), 0, 'Should return an empty list if no files match the pattern')
