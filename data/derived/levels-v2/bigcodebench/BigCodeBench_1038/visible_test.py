from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import socket
import threading
SERVER_ADDRESS = 'localhost'
BUFFER_SIZE = 1024

class TestCases(unittest.TestCase):
    """Test cases for task_func."""

    def setUp(self):
        """Set up a server socket for testing."""
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.bind((SERVER_ADDRESS, 0))
        self.server_socket.listen(1)
        self.port = self.server_socket.getsockname()[1]

    def tearDown(self):
        """Close the server socket after each test."""
        self.server_socket.close()

    def client_thread_function(self, responses, request_message):
        """Function to simulate a client sending a request and receiving a response."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client_socket:
            client_socket.connect((SERVER_ADDRESS, self.port))
            client_socket.send(request_message + b'\n')
            response = client_socket.recv(BUFFER_SIZE).decode()
            responses.append(response)

    def test_response_contains_greeting(self):
        """Test if the response from the server contains a greeting."""
        responses = []
        client_thread = threading.Thread(target=self.client_thread_function, args=(responses, b'Test request'))
        client_thread.start()
        client_socket, _ = self.server_socket.accept()
        task_func(client_socket)
        client_thread.join()
        self.assertTrue(responses)
        self.assertIn('Hello', responses[0])

    def test_handle_large_request(self):
        """
        Test how the function handles a request larger than the buffer size.
        """
        responses = []
        client_thread = threading.Thread(target=self.client_thread_function, args=(responses, b'a' * (BUFFER_SIZE + 1)))
        client_thread.start()
        client_socket, _ = self.server_socket.accept()
        task_func(client_socket)
        client_thread.join()
        self.assertIn('Hello', responses[0])

    def test_response_format(self):
        """
        Test if the response format from the server is correct.
        """
        responses = []
        client_thread = threading.Thread(target=self.client_thread_function, args=(responses, b'Format request'))
        client_thread.start()
        client_socket, _ = self.server_socket.accept()
        task_func(client_socket)
        client_thread.join()
        response_data = json.loads(responses[0])
        self.assertIn('time', response_data)
