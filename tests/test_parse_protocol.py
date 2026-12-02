"""Parser protocol v2: the field-extraction fixes of #9, checked on real pinned rows.

Protocol v1 is pinned byte for byte by ``test_reparse_committed.py``; these tests pin
what v2 changes and that v1 still behaves as committed on the same rows.
"""

from __future__ import annotations

import functools

import pytest

from wishrec.datasets import load_raw_rows
from wishrec.parse import ParseError, parse_task

MBPP_SHORT_ROW = {
    "task_id": 7,
    "code": "\ndef double(x):\n    return x * 2\n",
    "prompt": "Double it.",
    "source_file": "test",
    "test_imports": [],
    "test_list": [
        "assert double(1) == 2",
        "assert double(2) == 4",
        "assert double(3) == 6",
    ],
    "test": (
        "def assertion(out, exp, atol):\n"
        "    assert out == exp\n"
        "inputs = [[1], [2], [3]]\n"
        "results = [[2], [4], [6]]\n"
        "for i, (inp, exp) in enumerate(zip(inputs, results)):\n"
        "    assertion(double(*inp), exp, 0)\n"
    ),
}


@functools.cache
def _raw_rows() -> dict[str, list[dict]]:
    return load_raw_rows()


def _row(source: str, task_id: str) -> dict:
    """Return one pinned raw row, e.g. ``_row("mbppplus", "607")``."""
    for row in _raw_rows()[source]:
        if str(row["task_id"]) == task_id:
            return row
    raise KeyError(f"{source}/{task_id}")


def test_unknown_protocol_is_rejected():
    with pytest.raises(ValueError, match="protocol"):
        parse_task("mbppplus", _row("mbppplus", "607"), protocol="v3")


def test_v1_is_the_default_protocol():
    row = _row("mbppplus", "607")
    assert parse_task("mbppplus", row) == parse_task("mbppplus", row, protocol="v1")


def test_mbpp_v1_keeps_the_first_sentence_intent():
    task = parse_task("mbppplus", _row("mbppplus", "607"), protocol="v1")
    assert task.fields["intent"] == "Write a function to search a string for a regex pattern."
    assert "a start index and an end index" in task.fields["constraints"]


def test_mbpp_v2_intent_keeps_the_return_requirement_of_607():
    row = _row("mbppplus", "607")
    task = parse_task("mbppplus", row, protocol="v2")
    # The source prompt misspells one word, so compare with the prompt itself.
    assert task.fields["intent"] == " ".join(str(row["prompt"]).split())
    assert task.fields["intent"].startswith(
        "Write a function to search a string for a regex pattern. The function should return"
    )
    assert task.fields["intent"].endswith("a start index and an end index.")
    assert task.fields["constraints"] == ""
    assert task.fields["error_behaviour"] == ""


def test_mbpp_v2_intent_is_not_cut_mid_formula_in_162():
    task = parse_task("mbppplus", _row("mbppplus", "162"), protocol="v2")
    assert task.fields["intent"] == (
        "Write a function to calculate the sum (n - 2*i) from i=0 to n // 2, for instance "
        "n + (n-2) + (n-4)... (until n-x =< 0)."
    )
    assert task.fields["constraints"] == ""


@pytest.mark.parametrize("task_id", ["160", "271", "744"])
def test_mbpp_v2_one_sentence_request_is_not_its_own_error_field(task_id):
    # Each prompt is one sentence with an error cue ("None", "raised"); it is the request.
    task = parse_task("mbppplus", _row("mbppplus", task_id), protocol="v2")
    assert task.fields["error_behaviour"] == ""
    assert task.fields["intent"] == " ".join(str(_row("mbppplus", task_id)["prompt"]).split())


def test_he_v2_first_sentence_with_an_error_cue_is_not_an_error_field():
    row = {
        "task_id": "HumanEval/0",
        "entry_point": "first",
        "prompt": (
            "def first(xs: list) -> object:\n"
            '    """Return None for an empty list, else its first element.\n'
            "    >>> first([])\n"
            '    """\n'
        ),
        "canonical_solution": "    return xs[0] if xs else None\n",
        "test": (
            "def check(candidate):\n"
            "    inputs = [[[]], [[1]], [[2, 3]]]\n"
            "    results = [None, 1, 2]\n"
            "    for inp, exp in zip(inputs, results):\n"
            "        assert candidate(*inp) == exp\n"
        ),
    }
    v1 = parse_task("humanevalplus", row, protocol="v1")
    v2 = parse_task("humanevalplus", row, protocol="v2")
    assert v1.fields["error_behaviour"] == (
        "- Return None for an empty list, else its first element."
    )
    assert v2.fields["error_behaviour"] == ""
    assert v2.fields["intent"] == "Return None for an empty list, else its first element."


def test_mbpp_v2_validates_the_intent():
    assert parse_task("mbppplus", MBPP_SHORT_ROW, protocol="v1").fields["intent"] == "Double it."
    with pytest.raises(ParseError, match="fewer than 5 tokens"):
        parse_task("mbppplus", MBPP_SHORT_ROW, protocol="v2")


def test_mbpp_v2_changes_only_the_prose_fields():
    row = _row("mbppplus", "607")
    v1 = parse_task("mbppplus", row, protocol="v1")
    v2 = parse_task("mbppplus", row, protocol="v2")
    for name in ("signature_types", "signature_untyped", "examples"):
        assert v2.fields[name] == v1.fields[name]
    assert (v2.stub, v2.visible_test, v2.hidden_test) == (v1.stub, v1.visible_test, v1.hidden_test)
    assert v2.meta == v1.meta


@pytest.mark.parametrize(
    ("source", "task_id"),
    [("humanevalplus", "HumanEval/2"), ("bigcodebench", "BigCodeBench/0")],
)
def test_protocol_is_accepted_by_every_source(source, task_id):
    row = _row(source, task_id)
    assert parse_task(source, row, protocol="v2").key == f"{source}/{task_id}"


# --------------------------------------------------------------------------------------
# HumanEval+ under v2: extracted fields leave the intent; example lines are examples
# --------------------------------------------------------------------------------------
LEAKED_EXAMPLE_TASKS = ["132", "137", "144", "151", "154", "158", "67", "90"]


def _items(field_text: str) -> list[str]:
    return [line.removeprefix("- ").strip() for line in field_text.splitlines() if line.strip()]


def test_he_v1_keeps_the_note_in_the_intent():
    task = parse_task("humanevalplus", _row("humanevalplus", "HumanEval/77"), protocol="v1")
    assert task.fields["constraints"] == "- you may assume the input is always valid."
    assert "you may assume the input is always valid." in task.fields["intent"]


def test_he_v2_moves_a_note_out_of_the_intent():
    task = parse_task("humanevalplus", _row("humanevalplus", "HumanEval/77"), protocol="v2")
    assert task.fields["constraints"] == "- you may assume the input is always valid."
    assert task.fields["intent"] == (
        "Write a function that takes an integer a and returns True if this ingeger is a cube "
        "of some integer number."
    )


def test_he_v2_moves_an_error_sentence_out_of_the_intent():
    task = parse_task("humanevalplus", _row("humanevalplus", "HumanEval/162"), protocol="v2")
    assert task.fields["intent"] == "Given a string 'text', return its md5 hash equivalent string."
    assert task.fields["error_behaviour"] == "- If 'text' is an empty string, return None."


def test_he_v2_takes_a_whole_note_block_as_one_constraint():
    task = parse_task("humanevalplus", _row("humanevalplus", "HumanEval/107"), protocol="v2")
    assert task.fields["constraints"] == (
        "- 1. 1 <= n <= 10^3 2. returned tuple has the number of even and odd integer "
        "palindromes respectively."
    )
    assert task.fields["intent"] == (
        "Given a positive integer n, return a tuple that has the number of even and odd "
        "integer palindromes that fall within the range(1, n), inclusive."
    )


def test_he_v2_output_lines_stay_in_their_example_block():
    task = parse_task("humanevalplus", _row("humanevalplus", "HumanEval/120"), protocol="v2")
    assert task.fields["intent"] == (
        "Given an array arr of integers and a positive integer k, return a sorted list of "
        "length k with the maximum k numbers in arr."
    )
    assert "Output: [-4, -3, 5]" in task.fields["examples"]
    assert "Output:" not in task.fields["intent"]
    assert task.fields["constraints"].startswith("- 1. The length of the array")


@pytest.mark.parametrize("number", LEAKED_EXAMPLE_TASKS)
def test_he_v2_moves_io_example_lines_into_examples(number):
    row = _row("humanevalplus", f"HumanEval/{number}")
    v1 = parse_task("humanevalplus", row, protocol="v1")
    v2 = parse_task("humanevalplus", row, protocol="v2")
    entry = row["entry_point"]
    assert v1.fields["examples"] == ""
    assert f"{entry}(" in v1.fields["intent"]
    assert v2.fields["examples"]
    for line in v2.fields["examples"].splitlines():
        assert line.startswith(f"{entry}(")
        assert line not in v2.fields["intent"]


def test_he_v2_example_line_detection_needs_a_literal_call_and_a_result():
    row = _row("humanevalplus", "HumanEval/90")
    task = parse_task("humanevalplus", row, protocol="v2")
    # The prose mention "next_smallest() that returns" is not an example.
    assert "Write a function next_smallest() that returns" in task.fields["intent"]
    assert task.fields["error_behaviour"] == "- Return None if there is no such element."
    assert task.fields["examples"].splitlines() == [
        "next_smallest([1, 2, 3, 4, 5]) == 2",
        "next_smallest([5, 1, 4, 3, 2]) == 2",
        "next_smallest([]) == None",
        "next_smallest([1, 1]) == None",
    ]


def test_mbpp_v2_moves_an_error_sentence_out_of_the_intent():
    task = parse_task("mbppplus", _row("mbppplus", "773"), protocol="v2")
    assert task.fields["intent"] == (
        "Write a function to find the occurrence and position of the substrings within a string."
    )
    assert task.fields["error_behaviour"] == "- Return None if there is no match."


@pytest.mark.parametrize("source", ["humanevalplus", "mbppplus"])
def test_v2_wishes_carry_no_deleted_field_text(source):
    for row in _raw_rows()[source]:
        try:
            task = parse_task(source, row, protocol="v2")
        except ParseError:
            continue
        intent = " ".join(task.fields["intent"].split())
        for name in ("constraints", "error_behaviour"):
            for item in _items(task.fields[name]):
                assert " ".join(item.split()) not in intent, (task.key, name, item)
        for line in task.fields["examples"].splitlines():
            if line.startswith((">>>", f"{task.entry_point}(")):
                assert " ".join(line.split()) not in intent, (task.key, line)


@pytest.mark.parametrize(
    ("number", "base_case"), [("46", "fib4(0) -> 0"), ("63", "fibfib(0) == 0")]
)
def test_he_v2_keeps_a_recursive_definition_in_the_intent(number, base_case):
    # Base cases next to a recursive rule are the specification, not I/O examples.
    task = parse_task("humanevalplus", _row("humanevalplus", f"HumanEval/{number}"), protocol="v2")
    assert base_case in task.fields["intent"]
    assert base_case not in task.fields["examples"]


# --------------------------------------------------------------------------------------
# v2 intent check: a requirement verb leading a clause, not only a seven-verb list
# --------------------------------------------------------------------------------------
RECOVERED_HE_TASKS = {
    "0": "Check if in given list of numbers",
    "4": "calculate Mean Absolute Deviation",
    "7": "Filter an input list of strings",
    "28": "Concatenate list of strings",
    "41": "This function outputs the number of such collisions.",
    "48": "Checks if given string is a palindrome",
    "53": "Add two numbers x and y",
    "60": "sum_to_n is a function that sums numbers from 1 to n.",
    "80": "Your task is to check if the string is happy or not.",
    "85": "add the even elements that are at odd indices",
    "105": "sort the integers that are between 1 and 9 inclusive",
    "115": "Your task is to use the buckets to empty the wells.",
    "138": "Evaluate whether the given number n",
    "140": "replace all spaces in it with underscores",
}


@pytest.mark.parametrize("number", sorted(RECOVERED_HE_TASKS, key=int))
def test_he_v2_accepts_an_intent_led_by_a_requirement_verb(number):
    row = _row("humanevalplus", f"HumanEval/{number}")
    with pytest.raises(ParseError, match="requirement verb"):
        parse_task("humanevalplus", row, protocol="v1")
    task = parse_task("humanevalplus", row, protocol="v2")
    assert RECOVERED_HE_TASKS[number] in task.fields["intent"]


@pytest.mark.parametrize("number", ["130", "139"])
def test_he_v2_still_rejects_an_intent_that_only_defines(number):
    # The request of these tasks sits after their examples; the prose only defines terms.
    with pytest.raises(ParseError, match="requirement verb"):
        parse_task("humanevalplus", _row("humanevalplus", f"HumanEval/{number}"), protocol="v2")


def test_he_v2_keeps_the_minimum_intent_length():
    with pytest.raises(ParseError, match="fewer than 5 tokens"):
        parse_task("humanevalplus", _row("humanevalplus", "HumanEval/55"), protocol="v2")


@pytest.mark.parametrize(
    "intent",
    [
        "You are given a string s.",
        "The Brazilian factorial is defined as the product of all factorials.",
        "Given a list of numbers, the sum of them is interesting.",
        "You have a string of lowercase letters.",
        "We need a list of the even numbers.",
        "Sum is defined as the total of all numbers.",
    ],
)
def test_v2_intent_without_a_requirement_is_rejected(intent):
    row = dict(MBPP_SHORT_ROW, prompt=intent)
    with pytest.raises(ParseError, match="requirement verb"):
        parse_task("mbppplus", row, protocol="v2")


@pytest.mark.parametrize(
    "intent",
    [
        "You have to sort the input list.",
        "You should sort the input list.",
        "Sum all numbers in the input list.",
        "Given two lists, merge them into one sorted list.",
    ],
)
def test_v2_intent_with_a_requirement_is_accepted(intent):
    row = dict(MBPP_SHORT_ROW, prompt=intent)
    assert parse_task("mbppplus", row, protocol="v2").fields["intent"] == intent


MBPP_URL_TASKS = {
    "734": (
        "Write a python function to find sum of products of all possible sublists of a given list."
    ),
    "736": (
        "Write a function to locate the left insertion point for a specified value in sorted order."
    ),
    "757": "Write a function to count the pairs of reverse strings in the given string list.",
    "803": "Write a function to check whether the given number is a perfect square or not.",
}


@pytest.mark.parametrize(("task_id", "intent"), sorted(MBPP_URL_TASKS.items()))
def test_mbpp_v2_strips_the_trailing_reference_url(task_id, intent):
    row = _row("mbppplus", task_id)
    assert "http" in str(row["prompt"])
    task = parse_task("mbppplus", row, protocol="v2")
    assert task.fields["intent"] == intent
    # The raw prompt is provenance and stays untouched.
    assert "http" in task.meta["prompt"]


def test_mbpp_v2_drops_a_dash_annotation_after_the_url():
    # 753: the URL is followed by "- in this case a verbatim copy of test cases".
    task = parse_task("mbppplus", _row("mbppplus", "753"), protocol="v2")
    assert task.fields["intent"] == "Write a function to find minimum k records from tuple list."


def test_mbpp_v2_keeps_the_data_that_follows_the_url():
    # 752: the sequence after the URL states the expected values, so it stays.
    task = parse_task("mbppplus", _row("mbppplus", "752"), protocol="v2")
    assert task.fields["intent"] == (
        "Write a function to find the nth jacobsthal number. "
        "0, 1, 1, 3, 5, 11, 21, 43, 85, 171, 341, 683, 1365, 2731, ..."
    )


@pytest.mark.parametrize(
    "tail",
    ["Reference: https://example.com/a-b/c", "See https://example.com/a", "https://example.com/a"],
)
def test_mbpp_v2_strips_labelled_and_bare_trailing_urls(tail):
    row = dict(MBPP_SHORT_ROW, prompt=f"Write a function that doubles its argument. {tail}")
    task = parse_task("mbppplus", row, protocol="v2")
    assert task.fields["intent"] == "Write a function that doubles its argument."


def test_mbpp_v2_a_prompt_that_is_only_a_url_is_rejected():
    row = dict(MBPP_SHORT_ROW, prompt="https://example.com/a")
    with pytest.raises(ParseError):
        parse_task("mbppplus", row, protocol="v2")


def test_mbpp_v2_no_wish_contains_a_url():
    for row in _raw_rows()["mbppplus"]:
        try:
            task = parse_task("mbppplus", row, protocol="v2")
        except ParseError:
            continue
        assert "http" not in task.fields["intent"], row["task_id"]


def _v2_intent(prompt: str) -> str:
    row = dict(MBPP_SHORT_ROW, prompt=prompt)
    return str(parse_task("mbppplus", row, protocol="v2").fields["intent"])


def test_mbpp_v2_keeps_a_url_the_request_operates_on():
    prompt = "Write a function that replaces https://example.com/a with the word LINK in a string."
    assert _v2_intent(prompt) == prompt


def test_mbpp_v2_keeps_a_dash_bullet_of_data_after_the_url():
    intent = _v2_intent("Write a function that doubles x. https://example.com/a\n- Expected: 2, 4.")
    assert intent == "Write a function that doubles x. - Expected: 2, 4."


def test_mbpp_v2_drops_only_the_annotation_line_and_keeps_later_text():
    intent = _v2_intent(
        "Write a function that doubles x. https://example.com/a - in this case a copy of tests\n"
        "Return an int."
    )
    assert intent == "Write a function that doubles x. Return an int."


def test_mbpp_v2_strips_consecutive_reference_links_on_their_own_lines():
    intent = _v2_intent(
        "Write a function that doubles x\nhttps://example.com/a\nhttps://example.com/b\n"
        "Return an int."
    )
    assert intent == "Write a function that doubles x Return an int."
