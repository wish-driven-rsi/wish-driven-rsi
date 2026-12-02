from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import numpy as np
import pandas as pd
import folium

class TestCases(unittest.TestCase):

    def test_default_parameters(self):
        np.random.seed(42)
        map_obj, city_data = task_func()
        self.assertEqual(len(city_data), 5)
        self.assertIsInstance(city_data, pd.DataFrame)
        self.assertIn('New York', city_data['City'].values)
        df_list = city_data.apply(lambda row: ','.join(row.values.astype(str)), axis=1).tolist()
        with open('df_contents.txt', 'w') as file:
            file.write(str(df_list))
        expect = ['New York,-45.1655572149495,81.12857515378491', 'London,83.51781905210584,17.758527155466595', 'Beijing,-123.83328944072285,-61.92098633948352', 'Tokyo,-159.0898996194482,65.91170623948832', 'Sydney,36.40140422755516,37.45306400328819']
        self.assertEqual(df_list, expect, 'DataFrame contents should match the expected output')

    def test_custom_cities(self):
        custom_cities = ['Paris', 'Berlin']
        _, city_data = task_func(cities=custom_cities)
        self.assertEqual(len(city_data), 2)
        self.assertTrue(all((city in city_data['City'].values for city in custom_cities)))

    def test_invalid_dic(self):
        with self.assertRaises(ValueError):
            task_func(dic={'Lon': 'invalid', 'Lat': (-90, 90)})
