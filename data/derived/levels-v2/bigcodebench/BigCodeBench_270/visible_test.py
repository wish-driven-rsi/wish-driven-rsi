from solution import task_func
from solution import *  # BigCodeBench official harness runs test and solution
                          # in one namespace; this keeps module constants resolved.
import unittest
from faker import Faker
fake = Faker()

class TestCases(unittest.TestCase):

    def test_empty_string(self):
        self.assertEqual(task_func(''), {})

    def test_single_word(self):
        word = fake.word()
        self.assertEqual(task_func(word)[word], 1)

    def test_multiple_words(self):
        sentence = fake.sentence()
        expected_result = {}
        for word in sentence.split():
            expected_result[word] = expected_result.get(word, 0) + 1
        self.assertEqual(len(task_func(sentence)), len(expected_result))
