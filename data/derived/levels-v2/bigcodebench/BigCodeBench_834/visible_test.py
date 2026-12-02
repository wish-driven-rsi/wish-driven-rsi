from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
import binascii
import io
import gzip

def generate_compressed_hex(original_string):
    """
    Helper function to generate a gzip-compressed hexadecimal string from an original string.
    """
    compressed_bytes = gzip.compress(original_string.encode('utf-8'))
    compressed_hex = binascii.hexlify(compressed_bytes).decode('utf-8')
    return compressed_hex

class TestCases(unittest.TestCase):

    def test_1(self):
        compressed_hex = generate_compressed_hex('HELLO')
        self.assertEqual(task_func(compressed_hex), 'HELLO')

    def test_2(self):
        compressed_hex = generate_compressed_hex('A')
        self.assertEqual(task_func(compressed_hex), 'A')

    def test_3(self):
        compressed_hex = generate_compressed_hex('12345')
        self.assertEqual(task_func(compressed_hex), '12345')
