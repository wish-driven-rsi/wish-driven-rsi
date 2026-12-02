from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import requests_mock
import requests
# Constants
SUCCESS_RESPONSE = {
    'status': 'success',
    'message': 'Data received successfully.'
}
ERROR_RESPONSE = {
    'status': 'error',
    'message': 'Invalid data received.'
}
class TestCases(unittest.TestCase):
    @requests_mock.mock()
    def test_invalid_content_type_header(self, m):
        # Mock the POST request to return a 400 status code for invalid content type
        m.post("http://testserver/", status_code=400, json=ERROR_RESPONSE)
        response = requests.post("http://testserver/", headers={"Content-Type": "text/plain"})
        self.assertEqual(response.json(), ERROR_RESPONSE)
        self.assertEqual(response.status_code, 400)
    @requests_mock.mock()
    def test_missing_data_in_request(self, m):
        # Mock the POST request to return a 400 status code for missing 'data' key
        m.post("http://testserver/", status_code=400, json=ERROR_RESPONSE)
        response = requests.post("http://testserver/", json={"wrong_key": "value"})
        self.assertEqual(response.json(), ERROR_RESPONSE)
        self.assertEqual(response.status_code, 400)
    @requests_mock.mock()
    def test_valid_post_request(self, m):
        m.post("http://testserver/", text=json.dumps(SUCCESS_RESPONSE))
        response = requests.post("http://testserver/", json={"data": "value"})
        self.assertEqual(response.json(), SUCCESS_RESPONSE)
        self.assertEqual(response.status_code, 200)
    @requests_mock.mock()
    def test_response_content_type(self, m):
        # Mock the POST request and explicitly set the 'Content-Type' header
        headers = {'Content-Type': 'application/json'}
        m.post("http://testserver/", json=SUCCESS_RESPONSE, headers=headers)
        response = requests.post("http://testserver/", json={"data": "value"})
        self.assertEqual(response.headers["Content-Type"], "application/json")
    @requests_mock.mock()
    def test_incorrect_http_method(self, m):
        m.get("http://testserver/", status_code=405)
        response = requests.get("http://testserver/")
        self.assertEqual(response.status_code, 405)
