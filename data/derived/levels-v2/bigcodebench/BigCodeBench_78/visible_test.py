from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from unittest.mock import patch
from django.http import HttpRequest, FileResponse
from django.conf import settings
if not settings.configured:
    settings.configure()

class TestCases(unittest.TestCase):

    def setUp(self):
        self.request = HttpRequest()
        self.header = ['id', 'name', 'email']
        self.csv_data = [['1', 'John Doe', 'john@example.com'], ['2', 'Jane Doe', 'jane@example.com']]

    @patch('csv.writer')
    @patch('io.StringIO')
    def test_response_type(self, mock_string_io, mock_csv_writer):
        response = task_func(self.request, self.header, self.csv_data)
        self.assertIsInstance(response, FileResponse)

    @patch('csv.writer')
    @patch('io.StringIO')
    def test_response_status_code(self, mock_string_io, mock_csv_writer):
        response = task_func(self.request, self.header, self.csv_data)
        self.assertEqual(response.status_code, 200)

    @patch('csv.writer')
    @patch('io.StringIO')
    def test_content_type(self, mock_string_io, mock_csv_writer):
        response = task_func(self.request, self.header, self.csv_data)
        self.assertEqual(response['Content-Type'], 'text/csv')
