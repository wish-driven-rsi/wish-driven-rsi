from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from unittest.mock import patch
from flask import Flask, request
import logging
import os
import tempfile

class TestCases(unittest.TestCase):

    def setUp(self):
        self.template_folder = tempfile.mkdtemp()
        self.index_html_path = os.path.join(self.template_folder, 'index.html')
        with open(self.index_html_path, 'w') as f:
            f.write('<html><body>{{ data }}</body></html>')

    def tearDown(self):
        os.remove(self.index_html_path)
        os.rmdir(self.template_folder)

    def test_app_creation(self):
        """Test if the function properly creates an app with given parameters."""
        app = task_func(self.template_folder)
        app.config['TESTING'] = True
        self.assertIsInstance(app, Flask, 'The function should return a Flask app instance.')
        self.assertEqual(app.template_folder, self.template_folder, 'The template folder should be set correctly.')

    def test_app_instance(self):
        """Test if the function returns a Flask app instance."""
        app = task_func(self.template_folder)
        app.config['TESTING'] = True
        self.assertIsInstance(app, Flask)

    def test_template_folder_configuration(self):
        """Test if the template folder is correctly configured."""
        app = task_func(self.template_folder)
        app.config['TESTING'] = True
        self.assertEqual(app.template_folder, self.template_folder, 'The template folder should be set correctly.')
