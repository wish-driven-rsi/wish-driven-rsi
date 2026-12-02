from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import requests_mock
import requests
SUCCESS_RESPONSE = {'status': 'success', 'message': 'Data received successfully.'}
ERROR_RESPONSE = {'status': 'error', 'message': 'Invalid data received.'}

class TestCases(unittest.TestCase):

    @requests_mock.mock()
    def test_invalid_content_type_header(self, m):
        m.post('http://testserver/', status_code=400, json=ERROR_RESPONSE)
        response = requests.post('http://testserver/', headers={'Content-Type': 'text/plain'})
        self.assertEqual(response.json(), ERROR_RESPONSE)
        self.assertEqual(response.status_code, 400)

    @requests_mock.mock()
    def test_missing_data_in_request(self, m):
        m.post('http://testserver/', status_code=400, json=ERROR_RESPONSE)
        response = requests.post('http://testserver/', json={'wrong_key': 'value'})
        self.assertEqual(response.json(), ERROR_RESPONSE)
        self.assertEqual(response.status_code, 400)

    @requests_mock.mock()
    def test_valid_post_request(self, m):
        m.post('http://testserver/', text=json.dumps(SUCCESS_RESPONSE))
        response = requests.post('http://testserver/', json={'data': 'value'})
        self.assertEqual(response.json(), SUCCESS_RESPONSE)
        self.assertEqual(response.status_code, 200)
