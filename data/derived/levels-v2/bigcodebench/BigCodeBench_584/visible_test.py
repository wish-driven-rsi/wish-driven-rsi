from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from unittest.mock import patch
import rsa
from hashlib import sha256

class TestCases(unittest.TestCase):

    @patch('urllib.request.urlopen')
    def test_return_type(self, mock_urlopen):
        mock_urlopen.return_value.read.return_value = b'test content'
        pub_key, signed_hash, hash_value = task_func('https://www.example.com')
        self.assertIsInstance(pub_key, rsa.PublicKey)
        self.assertIsInstance(signed_hash, str)
        self.assertIsInstance(hash_value, bytes)

    @patch('urllib.request.urlopen')
    def test_valid_signature(self, mock_urlopen):
        mock_urlopen.return_value.read.return_value = b'test content'
        pub_key, signed_hash, hash_value = task_func('https://www.example.com')
        content_hash = sha256(b'test content').digest()
        try:
            rsa.verify(content_hash, bytes.fromhex(signed_hash), pub_key)
            verified = True
        except rsa.VerificationError:
            verified = False
        self.assertTrue(verified)

    @patch('urllib.request.urlopen')
    def test_hashing_of_content(self, mock_urlopen):
        mock_urlopen.return_value.read.return_value = b'test content'
        pub_key, signed_hash, hash_value = task_func('https://www.example.com')
        self.assertEqual(sha256(b'test content').digest(), hash_value)
