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
