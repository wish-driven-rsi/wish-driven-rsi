"""Why clarification does not recover the specification gap in the r3 pilot.

The r3 (v2) pilot found that the full specification beats the plain wish loop (B1 - H0
= +12.0 pp) while no clarification condition measurably closes the gap.  This analysis
reads the committed pilot units and the v2 level records and asks four descriptive
questions, all with deterministic, offline text measures (no model call, no network):

1. **Question profile.**  How many questions each clarification condition asked and which
   detector categories they targeted.  H3 and DISCARD carry the detector's category label
   on every question.  H2's free-form questions have no label, so they are classified by
   fixed keyword rules (:data:`QUESTION_RULES`); the rules are a transparent heuristic, not
   a validated classifier.
2. **Answer fidelity.**  Does a stakeholder answer carry information that is in the L0
   field for the asked category but not in what the agent already sees?  "What the agent
   already sees" is the exact first user message of the H0 unit for the same task (the
   smoothed wish, the stub and the three visible tests); the narrower "wish only" baseline
   is reported beside it.  Two measures are used: the recall of the field's *novel* content
   tokens (field tokens absent from the baseline) and the presence of the field's novel
   *literals* (exception class names, multi-digit numbers and quoted strings).  An answer
   is ``informative`` when it contains at least one novel L0 literal or recalls at least
   :data:`COVERAGE_THRESHOLD` of the novel tokens.  Possible invented requirements are
   flagged in two ways: literals in the answer that occur neither in the L0 text nor in the
   question, and substantive answers to a category whose L0 field is empty.
3. **Uptake.**  Do agents use the answers?  H3 and DISCARD share the detector questions on
   every (task, sample); DISCARD withholds the answers.  For every answer literal that the
   agent could not have seen (absent from the H0 prompt), the analysis checks whether it
   appears in the H3 final solution, the DISCARD final solution and the H0 final solution of
   the same (task, sample).  Pass@1 differences are then split by whether the task's
   answers were informative, with paired task-level bootstrap intervals.
4. **Where the gap lives.**  Per omitted L0 category, B1 - H0 and H3 - H0 over the tasks
   whose L0 has that field (the grouping already in ``summary.json``, which is checked
   here), split further by whether the detector asked about the category, and per source.

Limitations, also printed in the Markdown: token overlap rewards paraphrase that reuses
spec vocabulary and misses paraphrase that does not; literal matching is exact and
case-sensitive for strings; the H2 keyword rules are a heuristic; the generator samples at
temperature 0.7, so solution text differs between any two units and "differs" is not
evidence of uptake on its own; subgroup intervals are wide.

Run with ``python -m wishrec.analysis.clarification``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..harness.bootstrap import (
    BOOTSTRAP_SEED,
    RESAMPLES,
    bootstrap_indices,
    load_task_means,
    paired_interval,
)
from ..harness.prompts import NOT_SPECIFIED
from . import dumps_deterministic, fmt, round_or_none, sha256_file

DEFAULT_RUN = Path("results/runs/r3-pilot")
DEFAULT_TASKS = Path("results/levels-v2/tasks.jsonl")
OUTPUT_DIR = Path("results/analysis-r3")

#: Conditions whose units are read; B1 enters only through ``results.jsonl``.
UNIT_CONDITIONS = ("H0", "H2", "H3", "DISCARD")

#: L0 categories deleted at L3 (intent is the wish itself and is never deleted).
CATEGORIES = ("signature_types", "examples", "constraints", "error_behaviour")

#: An answer is informative when it recalls at least this share of the novel field tokens.
COVERAGE_THRESHOLD = 0.2
#: Alternative thresholds reported as a sensitivity check.
SENSITIVITY_THRESHOLDS = (0.1, 0.2, 0.3)

#: Number of verbatim characters kept for an example answer in the report.
EXAMPLE_CHARS = 420

#: Function words and section headers that carry no requirement information.  Headers
#: such as "args" or "requirements" occur in every L0 field and would otherwise count as
#: novel information.
_STOPWORD_TEXT = """
    a an the and or but if then else of to in on at by for with from as into onto over
    under is are was were be been being has have had do does did not no nor so than that
    this these those it its they them their there here which who whom whose what when where
    why how all any each every both either neither some such same other own only also just
    can could should would will shall may might must very more most less least about above
    below after before between through during per via up down out off again further once
    we you your i he she his her our us me my mine yours
    args arg returns return raises raise requirements requirement notes note example
    examples parameters parameter function func task_func following follows
"""
STOPWORDS = frozenset(_STOPWORD_TEXT.split())

_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?")
_EXCEPTION = re.compile(r"\b(?:[A-Z][A-Za-z0-9]*)?(?:Error|Exception|Warning)\b")
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.]*\w)")
_SINGLE_QUOTED = re.compile(r"(?<![A-Za-z0-9])'([^'\n]{1,60})'(?![A-Za-z0-9])")
_DOUBLE_QUOTED = re.compile(r'(?<![A-Za-z0-9])"([^"\n]{1,60})"(?![A-Za-z0-9])')
_WISH = re.compile(r"## Wish\n\n(.*?)(?:\n\n## |\Z)", re.DOTALL)

#: Keyword rules for H2's free-form questions, in priority order: the first matching
#: category is the question's primary label; every matching category is a secondary label.
QUESTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "error_behaviour",
        re.compile(
            r"\b(raises?|raised|exceptions?|errors?|invalid|malformed|permission|"
            r"not (?:accessible|present|exist|found|supported|valid)|does not exist|"
            r"non-numeric|fails?|failure)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "examples",
        re.compile(
            r"(expected (?:output|result|return(?: value)?) (?:for|of|when)|"
            r"\bexample (?:input|output|call)|\bprovide an example|\bgive an example|"
            r"\bsample (?:input|output)|\bfor (?:the )?input\b|\bif the input is\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "constraints",
        re.compile(
            r"\b(empty|duplicates?|negative|zero|order(?:ing|ed)?|sort(?:ed|ing)?|unique|"
            r"bounds?|range|limits?|large|edge cases?|single element|at least|at most|"
            r"guaranteed|constraints?|whitespace|special characters|"
            r"case[- ]sensitive|case[- ]sensitivity|"
            r"efficien\w*|seed|overflow|precision|round(?:ed|ing)?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "signature_types",
        re.compile(
            r"\b(return(?:s|ed)?|types?|format|parameters?|arguments?|signature|dtypes?|"
            r"columns?|keys?|output)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "intent",
        re.compile(
            r"\b(formula|definition|defined|define|purpose|meaning|mean|base case|"
            r"behaviour|behavior|calculate[sd]?|calculating|calculation|comput\w*)\b",
            re.IGNORECASE,
        ),
    ),
)
UNCLASSIFIED = "unclassified"


# --------------------------------------------------------------------------------------
# Deterministic text measures
# --------------------------------------------------------------------------------------


def content_tokens(text: str | None) -> frozenset[str]:
    """Return the lower-cased content tokens of ``text``.

    Tokens are identifiers (``[A-Za-z_][A-Za-z0-9_]*``) and numbers.  Stopwords, spec
    section headers and one-letter alphabetic tokens are dropped; numbers are kept at any
    length because a constant such as ``0`` can be a requirement.
    """
    if not text:
        return frozenset()
    tokens = set()
    for raw in _TOKEN.findall(text):
        token = raw.lower()
        if token in STOPWORDS:
            continue
        if len(token) == 1 and not token.isdigit():
            continue
        tokens.add(token)
    return frozenset(tokens)


def token_recall(answer_tokens: frozenset[str], target: frozenset[str]) -> float | None:
    """Share of ``target`` tokens present in ``answer_tokens``; ``None`` for an empty target."""
    if not target:
        return None
    return len(answer_tokens & target) / len(target)


def extract_literals(text: str | None) -> dict[str, list[str]]:
    """Extract checkable literals from ``text``, sorted and de-duplicated per kind.

    ``exception``
        class names ending in ``Error``, ``Exception`` or ``Warning`` (including the bare
        names ``Exception`` and ``Warning``).
    ``number``
        integers and decimals other than single digits 0-9 (single digits are mostly list
        enumerators and small counts, which would swamp the signal).
    ``string``
        the inner text of single- or double-quoted spans of 2 to 60 characters (one-character
        strings such as column letters are too common to be evidence).
    """
    if not text:
        return {"exception": [], "number": [], "string": []}
    exceptions = set(_EXCEPTION.findall(text))
    numbers = {
        value
        for value in _NUMBER.findall(text)
        if not (len(value.lstrip("-")) == 1 and value.lstrip("-").isdigit())
    }
    strings = {
        inner.strip()
        for pattern in (_SINGLE_QUOTED, _DOUBLE_QUOTED)
        for inner in pattern.findall(text)
        if len(inner.strip()) >= 2
    }
    return {
        "exception": sorted(exceptions),
        "number": sorted(numbers),
        "string": sorted(strings),
    }


def literal_in(literal: str, kind: str, text: str | None) -> bool:
    """Whether ``literal`` of ``kind`` occurs in ``text``.

    Exceptions and numbers need a word boundary on both sides (so ``10`` does not match
    ``100``); strings are matched as case-sensitive substrings, regardless of quoting.
    """
    if not text:
        return False
    if kind == "string":
        return literal in text
    if kind not in {"exception", "number"}:
        raise ValueError(f"unknown literal kind {kind!r}")
    if kind == "exception":
        pattern = r"\b" + re.escape(literal) + r"\b"
    else:
        # A "-" directly before the digits (not itself preceded by a word character, so
        # "1-10" is a range) is a minus sign: "10" must not match inside "-10".
        sign_guard = "" if literal.startswith("-") else r"(?<!(?<!\w)-)"
        pattern = r"(?<![\w.])" + sign_guard + re.escape(literal) + r"(?!\w|\.\d)"
    return re.search(pattern, text) is not None


def flatten_literals(literals: Mapping[str, Iterable[str]]) -> list[tuple[str, str]]:
    """Return ``(kind, literal)`` pairs in a stable order."""
    return [(kind, value) for kind in sorted(literals) for value in sorted(literals[kind])]


def is_refusal(answer: str | None) -> bool:
    """Whether ``answer`` is missing, empty or the documented stakeholder refusal."""
    if answer is None:
        return True
    text = str(answer).strip()
    return not text or text == NOT_SPECIFIED


def classify_question(question: str) -> list[str]:
    """Return every :data:`QUESTION_RULES` category matching ``question``, in priority order.

    An empty list means the question is unclassified.  The first element is the primary
    label.
    """
    return [name for name, pattern in QUESTION_RULES if pattern.search(question or "")]


def normalise_code(code: str | None) -> str:
    """Normalise a solution for equality: strip trailing whitespace and blank edges."""
    if not code:
        return ""
    return "\n".join(line.rstrip() for line in str(code).strip().splitlines())


def extract_wish(user_message: str) -> str:
    """Return the ``## Wish`` section of a task prompt (empty if the section is absent)."""
    match = _WISH.search(user_message or "")
    return match.group(1).strip() if match else ""


# --------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskSpec:
    """What the analysis needs to know about one pilot task."""

    key: str
    source: str
    l0: str
    fields: Mapping[str, str]
    presence: Mapping[str, bool]
    wish: str
    context: str

    def novel_tokens(self, category: str, *, baseline: str = "context") -> frozenset[str]:
        """Content tokens of the category's L0 field that the baseline text lacks."""
        reference = self.context if baseline == "context" else self.wish
        return content_tokens(self.fields.get(category, "")) - content_tokens(reference)

    def novel_literals(self, category: str | None) -> list[tuple[str, str]]:
        """Literals of the category's L0 field (or the whole L0) absent from the context."""
        source = self.l0 if category is None else self.fields.get(category, "")
        return [
            (kind, value)
            for kind, value in flatten_literals(extract_literals(source))
            if not literal_in(value, kind, self.context)
        ]

    def all_novel_tokens(self) -> frozenset[str]:
        """Content tokens of every deleted L0 field that the context lacks."""
        tokens: frozenset[str] = frozenset()
        for category in CATEGORIES:
            tokens |= self.novel_tokens(category)
        return tokens


UnitKey = tuple[str, int]


def load_units(units_dir: Path, conditions: Sequence[str]) -> dict[str, dict[UnitKey, dict]]:
    """Load unit records as ``{condition: {(task_key, sample_index): unit}}``."""
    loaded: dict[str, dict[UnitKey, dict]] = {}
    for condition in conditions:
        per: dict[UnitKey, dict] = {}
        for path in sorted((units_dir / condition).glob("*/*.json")):
            unit = json.loads(path.read_text(encoding="utf-8"))
            key = (str(unit["task_key"]), int(unit["sample_index"]))
            if key in per:
                raise ValueError(f"duplicate unit {condition}/{key}")
            per[key] = unit
        if not per:
            raise ValueError(f"{units_dir / condition}: no units")
        loaded[condition] = per
    return loaded


def units_digest(units_dir: Path, conditions: Sequence[str]) -> str:
    """SHA-256 over the relative paths and bytes of the units this analysis reads."""
    digest = hashlib.sha256()
    for condition in conditions:
        for path in sorted((units_dir / condition).glob("*/*.json")):
            digest.update(path.relative_to(units_dir).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def first_user_message(unit: Mapping[str, Any]) -> str:
    """Return the content of the unit's first user message."""
    for message in unit.get("messages") or []:
        if message.get("role") == "user":
            return str(message.get("content") or "")
    raise ValueError(f"unit {unit.get('task_key')} has no user message")


def load_specs(tasks_path: Path, h0_units: Mapping[UnitKey, dict]) -> dict[str, TaskSpec]:
    """Build a :class:`TaskSpec` for every task with an H0 unit.

    The context is the first user message of the task's sample-0 H0 unit, i.e. exactly
    what a no-clarification agent saw.
    """
    wanted = {task for task, _ in h0_units}
    records: dict[str, dict] = {}
    with tasks_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record["key"] in wanted:
                records[record["key"]] = record
    missing = sorted(wanted - set(records))
    if missing:
        raise ValueError(f"{tasks_path}: missing pilot tasks {missing[:3]}")
    specs: dict[str, TaskSpec] = {}
    for key in sorted(wanted):
        record = records[key]
        context = first_user_message(h0_units[(key, 0)])
        specs[key] = TaskSpec(
            key=key,
            source=str(record["source"]),
            l0=str(record["levels"]["L0"]),
            fields={name: str(record["fields"].get(name) or "") for name in CATEGORIES},
            presence={name: bool(record["field_presence"].get(name)) for name in CATEGORIES},
            wish=extract_wish(context),
            context=context,
        )
    return specs


# --------------------------------------------------------------------------------------
# Answer audit
# --------------------------------------------------------------------------------------


def audit_answer(
    answer: str | None,
    question: str,
    category: str | None,
    spec: TaskSpec,
    *,
    threshold: float = COVERAGE_THRESHOLD,
) -> dict[str, Any]:
    """Audit one stakeholder answer against the task's L0 specification.

    ``category`` is the detector category asked (H3) or ``None`` for an unlabelled H2
    question, in which case novelty is measured against every deleted field at once.
    """
    refusal = is_refusal(answer)
    text = "" if refusal else str(answer)
    answer_tokens = content_tokens(text)
    if category is None:
        novel = spec.all_novel_tokens()
        novel_wish: frozenset[str] = frozenset()
        for name in CATEGORIES:
            novel_wish |= spec.novel_tokens(name, baseline="wish")
        field_present = any(spec.presence.values())
    else:
        novel = spec.novel_tokens(category)
        novel_wish = spec.novel_tokens(category, baseline="wish")
        field_present = bool(spec.presence.get(category))
    novel_literals = spec.novel_literals(category)
    literal_hits = [
        (kind, value) for kind, value in novel_literals if literal_in(value, kind, text)
    ]
    recall = token_recall(answer_tokens, novel)
    recall_wish = token_recall(answer_tokens, novel_wish)

    answer_literals = flatten_literals(extract_literals(text))
    unsupported = [
        (kind, value)
        for kind, value in answer_literals
        if not literal_in(value, kind, spec.l0) and not literal_in(value, kind, question)
    ]
    grounding = content_tokens(spec.l0) | content_tokens(question)
    unsupported_tokens = answer_tokens - grounding
    unsupported_share = len(unsupported_tokens) / len(answer_tokens) if answer_tokens else None

    informative = (not refusal) and (
        bool(literal_hits) or (recall is not None and recall >= threshold)
    )
    return {
        "refusal": refusal,
        "field_present": field_present,
        "novel_tokens": len(novel),
        "novel_tokens_hit": len(answer_tokens & novel),
        "recall_context": recall,
        "recall_wish": recall_wish,
        "novel_literals": len(novel_literals),
        "literal_hits": [f"{kind}:{value}" for kind, value in literal_hits],
        "unsupported_literals": [f"{kind}:{value}" for kind, value in unsupported],
        "unsupported_token_share": unsupported_share,
        "informative": informative,
        "substantive_absent_field": (not refusal) and category is not None and not field_present,
        "answer_literals_in_l0": [
            f"{kind}:{value}" for kind, value in answer_literals if literal_in(value, kind, spec.l0)
        ],
        "answer_literals": [f"{kind}:{value}" for kind, value in answer_literals],
    }


_LIBRARY_LINE = re.compile(r"^(?:Requirements:|- [A-Za-z_][\w.]*)$")


def is_library_only(field: str) -> bool:
    """Whether a constraints field only lists required modules (``Requirements:`` lines).

    BigCodeBench's "constraints" field is often just its import list, which the starting
    file already shows as import statements.
    """
    lines = [line.strip() for line in (field or "").splitlines() if line.strip()]
    return bool(lines) and all(_LIBRARY_LINE.match(line) for line in lines)


def field_composition(specs: Mapping[str, TaskSpec]) -> dict[str, Any]:
    """Per deleted category: tasks with the field and mean novel tokens vs the H0 prompt."""
    out: dict[str, Any] = {}
    for name in CATEGORIES:
        present = [spec for spec in specs.values() if spec.presence[name]]
        out[name] = {
            "tasks_with_field": len(present),
            "mean_novel_tokens": round_or_none(
                _mean(len(spec.novel_tokens(name)) for spec in present)
            ),
            "tasks_without_novel_tokens": sum(not spec.novel_tokens(name) for spec in present),
            "tasks_with_novel_literals": sum(bool(spec.novel_literals(name)) for spec in present),
        }
    out["constraints"]["library_list_only"] = sum(
        is_library_only(spec.fields["constraints"])
        for spec in specs.values()
        if spec.presence["constraints"]
    )
    return out


def _h3_answers(unit: Mapping[str, Any]) -> list[dict]:
    """Return the detector question records (category, question, answer) of a unit."""
    return list(unit.get("detector_questions") or [])


def _h2_answers(unit: Mapping[str, Any]) -> list[dict]:
    """Return the agent's own ask_stakeholder questions and answers in an H2 unit."""
    return list((unit.get("tools") or {}).get("questions") or [])


def _unit_id(condition: str, key: UnitKey) -> str:
    """Return a stable, human-readable unit id: ``COND/sample/task_key``."""
    return f"{condition}/{key[1]}/{key[0]}"


def _mean(values: Iterable[float | None]) -> float | None:
    """Mean of the non-``None`` values, or ``None`` when there are none."""
    kept = [float(v) for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


def _rate(numerator: int, denominator: int) -> float | None:
    """``numerator / denominator`` or ``None`` for an empty denominator."""
    return numerator / denominator if denominator else None


# --------------------------------------------------------------------------------------
# 1. Question profile
# --------------------------------------------------------------------------------------


def question_profile(units: Mapping[str, Mapping[UnitKey, dict]]) -> dict[str, Any]:
    """Questions per unit and the categories they target, per clarification condition."""
    profile: dict[str, Any] = {}
    for condition in ("H3", "DISCARD"):
        per = units[condition]
        counts = Counter(len(_h3_answers(unit)) for unit in per.values())
        categories = Counter(
            str(item["category"]) for unit in per.values() for item in _h3_answers(unit)
        )
        total = sum(categories.values())
        profile[condition] = {
            "units": len(per),
            "questions": total,
            "questions_per_unit": round_or_none(_rate(total, len(per))),
            "questions_per_unit_distribution": {str(k): v for k, v in sorted(counts.items())},
            "categories": dict(sorted(categories.items())),
            "category_share": {
                name: round_or_none(count / total) for name, count in sorted(categories.items())
            },
            "label_source": "detector category recorded on each question",
        }
    same = sum(
        [q["category"] for q in _h3_answers(units["H3"][key])]
        == [q["category"] for q in _h3_answers(units["DISCARD"].get(key, {}))]
        for key in units["H3"]
    )
    profile["DISCARD"]["same_questions_as_h3_units"] = same
    detector_stable = _detector_stable(units["H3"])
    profile["H3"]["tasks_with_identical_categories_across_samples"] = detector_stable

    per = units["H2"]
    counts = Counter(len(_h2_answers(unit)) for unit in per.values())
    primary: Counter[str] = Counter()
    any_label: Counter[str] = Counter()
    multi = 0
    total = 0
    for unit in per.values():
        for item in _h2_answers(unit):
            total += 1
            labels = classify_question(str(item.get("question") or ""))
            primary[labels[0] if labels else UNCLASSIFIED] += 1
            for label in labels:
                any_label[label] += 1
            multi += len(labels) > 1
    profile["H2"] = {
        "units": len(per),
        "questions": total,
        "questions_per_unit": round_or_none(_rate(total, len(per))),
        "questions_per_unit_distribution": {str(k): v for k, v in sorted(counts.items())},
        "categories": dict(sorted(primary.items())),
        "category_share": {
            name: round_or_none(count / total) for name, count in sorted(primary.items())
        },
        "categories_any_match": dict(sorted(any_label.items())),
        "multi_label_questions": multi,
        "label_source": "keyword rules (QUESTION_RULES), first match in priority order",
    }
    return profile


def _detector_stable(h3_units: Mapping[UnitKey, dict]) -> int:
    """Count the tasks whose detector categories are identical in every sample."""
    by_task: dict[str, set[tuple[str, ...]]] = {}
    for (task, _), unit in h3_units.items():
        cats = tuple(str(q["category"]) for q in _h3_answers(unit))
        by_task.setdefault(task, set()).add(cats)
    return sum(len(variants) == 1 for variants in by_task.values())


# --------------------------------------------------------------------------------------
# 2. Answer fidelity
# --------------------------------------------------------------------------------------


def audit_condition(
    units: Mapping[UnitKey, dict], specs: Mapping[str, TaskSpec], condition: str
) -> list[dict[str, Any]]:
    """Audit every stakeholder answer of an H3 or H2 condition, in unit order."""
    rows: list[dict[str, Any]] = []
    for key in sorted(units):
        unit = units[key]
        spec = specs[key[0]]
        items = _h2_answers(unit) if condition == "H2" else _h3_answers(unit)
        for index, item in enumerate(items):
            category = None if condition == "H2" else str(item["category"])
            question = str(item.get("question") or "")
            answer = item.get("answer")
            row = audit_answer(answer, question, category, spec)
            labels = classify_question(question) if condition == "H2" else [str(category)]
            row.update(
                {
                    "unit": _unit_id(condition, key),
                    "task_key": key[0],
                    "sample_index": key[1],
                    "index": index,
                    "category": category
                    if category is not None
                    else (labels[0] if labels else UNCLASSIFIED),
                    "question": question,
                    "answer": None if answer is None else str(answer),
                }
            )
            rows.append(row)
    return rows


def _summarise_audit(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate answer audits: refusals, coverage, literal hits and flags."""
    answered = [row for row in rows if not row["refusal"]]
    with_literals = [row for row in answered if row["novel_literals"]]
    present = [row for row in rows if row["field_present"]]
    absent = [row for row in rows if not row["field_present"]]
    sensitivity = {
        f"{threshold:.1f}": sum(
            bool(row["literal_hits"])
            or (row["recall_context"] is not None and row["recall_context"] >= threshold)
            for row in answered
        )
        for threshold in SENSITIVITY_THRESHOLDS
    }
    return {
        "answers": len(rows),
        "refusals": sum(row["refusal"] for row in rows),
        "refusal_rate": round_or_none(_rate(sum(row["refusal"] for row in rows), len(rows))),
        "field_present_answers": len(present),
        "refusals_with_field_present": sum(row["refusal"] for row in present),
        "field_absent_answers": len(absent),
        "substantive_with_field_absent": sum(not row["refusal"] for row in absent),
        "substantive_with_field_absent_and_unsupported_literal": sum(
            (not row["refusal"]) and bool(row["unsupported_literals"]) for row in absent
        ),
        "substantive": len(answered),
        "mean_recall_context": round_or_none(_mean(row["recall_context"] for row in answered)),
        "mean_recall_wish": round_or_none(_mean(row["recall_wish"] for row in answered)),
        "substantive_with_novel_literals": len(with_literals),
        "substantive_with_literal_hit": sum(bool(row["literal_hits"]) for row in with_literals),
        "informative": sum(row["informative"] for row in rows),
        "informative_rate_of_substantive": round_or_none(
            _rate(sum(row["informative"] for row in rows), len(answered))
        ),
        "informative_by_threshold": sensitivity,
        "with_unsupported_literal": sum(bool(row["unsupported_literals"]) for row in answered),
        "tasks_with_unsupported_literal": len(
            {row["task_key"] for row in answered if row["unsupported_literals"]}
        ),
        "with_unsupported_exception": sum(
            any(item.startswith("exception:") for item in row["unsupported_literals"])
            for row in answered
        ),
        "mean_unsupported_token_share": round_or_none(
            _mean(row["unsupported_token_share"] for row in answered)
        ),
    }


def answer_fidelity(
    h3_rows: Sequence[dict[str, Any]],
    h2_rows: Sequence[dict[str, Any]],
    specs: Mapping[str, TaskSpec],
) -> dict[str, Any]:
    """Answer fidelity overall and per category for H3, and overall for H2."""
    by_category = {
        name: _summarise_audit([row for row in h3_rows if row["category"] == name])
        for name in CATEGORIES
        if any(row["category"] == name for row in h3_rows)
    }
    unique = {(row["task_key"], row["category"], row["answer"]) for row in h3_rows}
    return {
        "H3": {
            "overall": _summarise_audit(h3_rows),
            "by_category": by_category,
            "distinct_task_category_answers": len(unique),
        },
        "fields": field_composition(specs),
        "constraints_refusals_with_library_only_field": sum(
            row["refusal"]
            and row["field_present"]
            and is_library_only(specs[row["task_key"]].fields["constraints"])
            for row in h3_rows
            if row["category"] == "constraints"
        ),
        "H2": {
            "overall": _summarise_audit(h2_rows),
            "note": (
                "H2 questions carry no category label, so novelty is measured against "
                "every deleted L0 field together and field_present means any field is present."
            ),
        },
    }


# --------------------------------------------------------------------------------------
# 3. Uptake
# --------------------------------------------------------------------------------------


def _bootstrap(differences: Sequence[float]) -> dict[str, Any]:
    """Mean of task-level differences with the shared percentile bootstrap interval."""
    values = np.asarray(list(differences), dtype=float)
    if values.size == 0:
        return {"tasks": 0, "mean": None, "ci95": None}
    indices = bootstrap_indices(values.size, RESAMPLES, BOOTSTRAP_SEED)
    low, high = paired_interval(values, indices)
    return {
        "tasks": int(values.size),
        "mean": round_or_none(float(values.mean())),
        "ci95": [round_or_none(low), round_or_none(high)],
    }


def _passed(unit: Mapping[str, Any]) -> float:
    """Return the unit's pass@1 indicator as a float (pass@1 when recorded, else pass)."""
    value = unit.get("pass_at_1", unit.get("pass"))
    return float(bool(value))


def uptake(
    units: Mapping[str, Mapping[UnitKey, dict]],
    specs: Mapping[str, TaskSpec],
    h3_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compare H3 with DISCARD (and H0) on the same (task, sample)."""
    h3, discard, h0 = units["H3"], units["DISCARD"], units["H0"]
    keys = sorted(set(h3) & set(discard) & set(h0))

    differs = sum(
        normalise_code(h3[k].get("final_solution"))
        != normalise_code(discard[k].get("final_solution"))
        for k in keys
    )
    pairs = [(a, b) for a in keys for b in keys if a[0] == b[0] and a[1] < b[1]]
    within = sum(
        normalise_code(h3[a].get("final_solution")) != normalise_code(h3[b].get("final_solution"))
        for a, b in pairs
    )

    # Literal uptake: answer literals the agent could not have seen without the answer.
    rows_by_unit: dict[UnitKey, list[dict[str, Any]]] = {}
    for row in h3_rows:
        rows_by_unit.setdefault((row["task_key"], row["sample_index"]), []).append(row)
    tallies: dict[str, Counter[str]] = {}
    instances: list[dict[str, Any]] = []
    for key in keys:
        spec = specs[key[0]]
        seen: set[tuple[str, str]] = set()
        for row in rows_by_unit.get(key, []):
            if row["refusal"]:
                continue
            for literal in row["answer_literals"]:
                kind, value = literal.split(":", 1)
                if (kind, value) in seen or literal_in(value, kind, spec.context):
                    continue
                seen.add((kind, value))
                supported = literal_in(value, kind, spec.l0)
                hit = {
                    name: literal_in(value, kind, units[name][key].get("final_solution"))
                    for name in ("H3", "DISCARD", "H0")
                }
                for bucket in (kind, "all", "in_l0" if supported else "not_in_l0"):
                    tally = tallies.setdefault(bucket, Counter())
                    tally["literals"] += 1
                    for name, present in hit.items():
                        tally[name] += present
                instances.append(
                    {
                        "unit": _unit_id("H3", key),
                        "kind": kind,
                        "literal": value,
                        "in_l0": supported,
                        "in_h3_solution": hit["H3"],
                        "in_discard_solution": hit["DISCARD"],
                        "in_h0_solution": hit["H0"],
                    }
                )
    literal_uptake = {
        bucket: {
            "literals": tally["literals"],
            "in_h3_solution": tally["H3"],
            "in_discard_solution": tally["DISCARD"],
            "in_h0_solution": tally["H0"],
            "h3_rate": round_or_none(_rate(tally["H3"], tally["literals"])),
            "discard_rate": round_or_none(_rate(tally["DISCARD"], tally["literals"])),
            "h0_rate": round_or_none(_rate(tally["H0"], tally["literals"])),
        }
        for bucket, tally in sorted(tallies.items())
    }

    # Pass@1 conditional on whether the task's answers carried missing L0 information.
    informative_unit = {
        key: any(row["informative"] for row in rows_by_unit.get(key, [])) for key in keys
    }
    tasks = sorted({task for task, _ in keys})
    task_samples = {task: [k for k in keys if k[0] == task] for task in tasks}
    groups: dict[str, list[str]] = {"informative": [], "not_informative": []}
    for task in tasks:
        flags = [informative_unit[k] for k in task_samples[task]]
        majority = sum(flags) * 2 > len(flags)
        groups["informative" if majority else "not_informative"].append(task)

    def task_diff(task: str, a: str, b: str) -> float:
        samples = task_samples[task]
        return sum(_passed(units[a][k]) - _passed(units[b][k]) for k in samples) / len(samples)

    conditional: dict[str, Any] = {}
    for group, members in [("all", tasks), *groups.items()]:
        conditional[group] = {
            "tasks": len(members),
            "H3_minus_DISCARD": _bootstrap([task_diff(t, "H3", "DISCARD") for t in members]),
            "H3_minus_H0": _bootstrap([task_diff(t, "H3", "H0") for t in members]),
            "DISCARD_minus_H0": _bootstrap([task_diff(t, "DISCARD", "H0") for t in members]),
        }
    discordant = Counter((bool(_passed(h3[k])), bool(_passed(discard[k]))) for k in keys)
    return {
        "pairs": len(keys),
        "final_solution_differs_h3_vs_discard": differs,
        "final_solution_differs_rate": round_or_none(_rate(differs, len(keys))),
        "reference_h3_sample_pairs": len(pairs),
        "reference_h3_sample_pairs_differ": within,
        "reference_differ_rate": round_or_none(_rate(within, len(pairs))),
        "literal_uptake": literal_uptake,
        "literal_instances": instances,
        "informative_units": sum(informative_unit.values()),
        "task_groups": {name: len(members) for name, members in groups.items()},
        "pass_conditional": conditional,
        "paired_units": {
            "both_pass": discordant[(True, True)],
            "h3_only": discordant[(True, False)],
            "discard_only": discordant[(False, True)],
            "neither": discordant[(False, False)],
        },
    }


# --------------------------------------------------------------------------------------
# 4. Where the gap lives
# --------------------------------------------------------------------------------------


def gap_by_category(
    results_path: Path,
    summary_path: Path,
    specs: Mapping[str, TaskSpec],
    h3_units: Mapping[UnitKey, dict],
) -> dict[str, Any]:
    """Per-category and per-source B1 - H0 gap and H3 recovery, with paired intervals.

    The category grouping (tasks whose L0 has the field) reproduces ``summary.json``'s
    ``by_category`` rows, which is asserted; the asked/not-asked split and the intervals
    are new.
    """
    task_means, _ = load_task_means(results_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    asked: dict[str, set[str]] = {}
    for (task, _), unit in h3_units.items():
        for item in _h3_answers(unit):
            asked.setdefault(str(item["category"]), set()).add(task)

    def block(members: Sequence[str]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "tasks": len(members),
            "sources": dict(sorted(Counter(specs[t].source for t in members).items())),
        }
        for condition in ("B1", "H0", "H3", "DISCARD"):
            values = [task_means[condition][t] for t in members]
            out[condition] = round_or_none(_mean(values))
        for a, b in (("B1", "H0"), ("H3", "H0"), ("DISCARD", "H0")):
            out[f"{a}_minus_{b}"] = _bootstrap(
                [task_means[a][t] - task_means[b][t] for t in members]
            )
        gap = out["B1_minus_H0"]["mean"]
        rec = out["H3_minus_H0"]["mean"]
        out["h3_recovery_share"] = round_or_none(rec / gap) if gap and rec is not None else None
        return out

    categories: dict[str, Any] = {}
    for name in CATEGORIES:
        present = sorted(t for t, spec in specs.items() if spec.presence[name])
        row = block(present)
        reported = summary["by_category"].get(name, {})
        if reported:
            if int(reported["tasks"]) != len(present):
                raise ValueError(f"{name}: task count disagrees with summary.json")
            for condition in ("B1", "H0", "H3"):
                expected = reported["conditions"][condition]["pass_at_1"]
                if abs(float(expected) - float(row[condition])) > 5e-4:
                    raise ValueError(f"{name}/{condition}: pass@1 disagrees with summary.json")
        row["asked"] = block([t for t in present if t in asked.get(name, set())])
        row["not_asked"] = block([t for t in present if t not in asked.get(name, set())])
        categories[name] = row
    sources = sorted({spec.source for spec in specs.values()})
    by_source = {
        source: block(sorted(t for t, spec in specs.items() if spec.source == source))
        for source in sources
    }
    return {
        "by_category": categories,
        "by_source": by_source,
        "all": block(sorted(specs)),
        "note": (
            "Category rows group tasks whose L0 has the field (categories overlap); "
            "B1/H0/H3 rows reproduce summary.json by_category."
        ),
    }


# --------------------------------------------------------------------------------------
# Examples, report and rendering
# --------------------------------------------------------------------------------------


def _clip(text: str | None, limit: int = EXAMPLE_CHARS) -> str:
    """Verbatim prefix of ``text`` with an ellipsis marker when clipped."""
    value = str(text or "")
    return value if len(value) <= limit else value[:limit].rstrip() + " [...]"


def select_examples(
    h3_rows: Sequence[dict[str, Any]],
    h2_rows: Sequence[dict[str, Any]],
    specs: Mapping[str, TaskSpec],
    instances: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Pick one deterministic example per finding (first unit in sorted order)."""
    sample0 = [row for row in h3_rows if row["sample_index"] == 0]

    def first(rows: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
        ordered = sorted(rows, key=lambda r: (r["task_key"], r["sample_index"], r["index"]))
        return ordered[0] if ordered else None

    picks: list[tuple[str, dict[str, Any] | None]] = [
        (
            "informative H3 answer (quotes a novel L0 literal)",
            first(r for r in sample0 if r["literal_hits"] and r["category"] == "examples"),
        ),
        (
            "H3 substantive answer to an error_behaviour question whose L0 field is empty",
            first(
                r
                for r in sample0
                if r["substantive_absent_field"] and r["category"] == "error_behaviour"
            ),
        ),
        (
            "H3 answer with a literal found neither in L0 nor in the question",
            first(
                r
                for r in sample0
                if r["unsupported_literals"] and r["field_present"] and r["category"] == "examples"
            ),
        ),
        (
            (
                "H3 constraints answer with the highest share of content words absent from L0 "
                "and the question (prose additions carry no literal)"
            ),
            max(
                (
                    r
                    for r in sample0
                    if r["category"] == "constraints" and r["unsupported_token_share"] is not None
                ),
                key=lambda r: (r["unsupported_token_share"], r["task_key"]),
                default=None,
            ),
        ),
        (
            "H3 refusal although the L0 field is present",
            first(r for r in sample0 if r["refusal"] and r["field_present"]),
        ),
        (
            "H2 agent question refused by the stakeholder (L0 field of the keyword category)",
            first(r for r in h2_rows if r["refusal"] and r["sample_index"] == 0),
        ),
    ]
    examples: list[dict[str, Any]] = []
    for title, row in picks:
        if row is None:
            continue
        spec = specs[row["task_key"]]
        category = row["category"] if row["category"] in CATEGORIES else None
        examples.append(
            {
                "title": title,
                "unit": row["unit"],
                "category": row["category"],
                "question": row["question"],
                "answer": _clip(row["answer"]),
                "l0_field": _clip(spec.fields.get(category, "")) if category else None,
                "literal_hits": row["literal_hits"],
                "unsupported_literals": row["unsupported_literals"],
                "answer_literals_in_l0": row["answer_literals_in_l0"],
                "unsupported_token_share": round_or_none(row["unsupported_token_share"]),
            }
        )
    taken = next(
        (
            item
            for item in instances
            if item["in_h3_solution"]
            and not item["in_discard_solution"]
            and item["kind"] != "number"
        ),
        None,
    )
    if taken is not None:
        examples.append(
            {
                "title": "answer literal used by H3 but not by DISCARD on the same sample",
                "unit": taken["unit"],
                "category": None,
                "question": None,
                "answer": f"{taken['kind']} literal {taken['literal']!r}",
                "l0_field": None,
                "literal_hits": [],
                "unsupported_literals": [] if taken["in_l0"] else [taken["literal"]],
                "answer_literals_in_l0": [taken["literal"]] if taken["in_l0"] else [],
                "unsupported_token_share": None,
            }
        )
    return examples


def analyse(run_dir: Path, tasks_path: Path) -> dict[str, Any]:
    """Run all four analyses on a committed pilot run directory."""
    units = load_units(run_dir / "units", UNIT_CONDITIONS)
    specs = load_specs(tasks_path, units["H0"])
    h3_rows = audit_condition(units["H3"], specs, "H3")
    h2_rows = audit_condition(units["H2"], specs, "H2")
    take = uptake(units, specs, h3_rows)
    report: dict[str, Any] = {
        "run": run_dir.name,
        "tasks": len(specs),
        "settings": {
            "coverage_threshold": COVERAGE_THRESHOLD,
            "sensitivity_thresholds": list(SENSITIVITY_THRESHOLDS),
            "bootstrap_resamples": RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "baseline_context": "first user message of the sample-0 H0 unit",
        },
        "question_profile": question_profile(units),
        "answer_fidelity": answer_fidelity(h3_rows, h2_rows, specs),
        "uptake": {k: v for k, v in take.items() if k != "literal_instances"},
        "gap": gap_by_category(
            run_dir / "results.jsonl", run_dir / "summary.json", specs, units["H3"]
        ),
        "examples": select_examples(h3_rows, h2_rows, specs, take["literal_instances"]),
        "inputs": {
            "units": {
                "path": (run_dir / "units").as_posix(),
                "conditions": list(UNIT_CONDITIONS),
                "sha256": units_digest(run_dir / "units", UNIT_CONDITIONS),
            },
            "results": {
                "path": (run_dir / "results.jsonl").as_posix(),
                "sha256": sha256_file(run_dir / "results.jsonl"),
            },
            "summary": {
                "path": (run_dir / "summary.json").as_posix(),
                "sha256": sha256_file(run_dir / "summary.json"),
            },
            "tasks": {"path": tasks_path.as_posix(), "sha256": sha256_file(tasks_path)},
        },
    }
    return report


def _pp(value: float | None) -> str:
    """Format a proportion difference in percentage points with a sign."""
    if value is None:
        return "—"
    # Adding 0.0 turns a rounded negative zero into a positive zero ("+0.0", not "-0.0").
    return f"{round(value * 100, 1) + 0.0:+.1f}"


def _ci(item: Mapping[str, Any]) -> str:
    """Format a bootstrap block as ``+d [lo, hi]`` in percentage points."""
    if not item.get("tasks") or item.get("ci95") is None:
        return "—"
    low, high = item["ci95"]
    return f"{_pp(item['mean'])} [{_pp(low)}, {_pp(high)}]"


def _pct(value: float | None) -> str:
    """Format a proportion as a percentage."""
    return "—" if value is None else f"{value * 100:.1f}%"


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render the report as concise Markdown tables plus verbatim examples."""
    qp = report["question_profile"]
    af = report["answer_fidelity"]
    up = report["uptake"]
    gap = report["gap"]
    lines = [
        f"# Why clarification does not close the gap ({report['run']})",
        "",
        (
            "Generated by `python -m wishrec.analysis.clarification` from committed artifacts "
            "(offline, deterministic). All measures are lexical; see Limitations."
        ),
        "",
        "## 1. Question profile",
        "",
        "| condition | units | questions/unit | distribution | categories asked |",
        "| --- | --- | --- | --- | --- |",
    ]
    for condition in ("H2", "H3", "DISCARD"):
        item = qp[condition]
        dist = ", ".join(f"{k}: {v}" for k, v in item["questions_per_unit_distribution"].items())
        cats = ", ".join(
            f"{name} {count} ({_pct(item['category_share'][name])})"
            for name, count in sorted(item["categories"].items(), key=lambda kv: (-kv[1], kv[0]))
        )
        lines.append(
            f"| {condition} | {item['units']} | {fmt(item['questions_per_unit'], 2)} | "
            f"{dist} | {cats} |"
        )
    lines += [
        "",
        (
            "H3 and DISCARD ask identical questions in "
            f"{qp['DISCARD']['same_questions_as_h3_units']} of {qp['DISCARD']['units']} "
            "paired units; the detector's categories are identical "
            f"across samples for {qp['H3']['tasks_with_identical_categories_across_samples']} of "
            f"{report['tasks']} tasks. H2 labels come from keyword rules (primary = first match; "
            f"{qp['H2']['multi_label_questions']} questions match more than one rule)."
        ),
        "",
        "## 2. Answer fidelity",
        "",
        (
            "Novel = present in the L0 field but absent from the agent's H0 prompt (wish, stub, "
            "visible tests). *Informative* = at least one novel L0 literal quoted, or recall of "
            f"novel field tokens >= {report['settings']['coverage_threshold']}."
        ),
        "",
        (
            "| answers | n | refused | refused, field present | substantive, field absent "
            "| mean recall (prompt / wish) | literal hit (of answers with novel literals) "
            "| informative | unsupported literal | unsupported exception |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def audit_row(label: str, item: Mapping[str, Any], *, labelled: bool = True) -> str:
        present = (
            f"{item['refusals_with_field_present']}/{item['field_present_answers']}"
            if labelled
            else "n/a"
        )
        absent = (
            f"{item['substantive_with_field_absent']}/{item['field_absent_answers']}"
            if labelled
            else "n/a"
        )
        return (
            f"| {label} | {item['answers']} | {item['refusals']} ({_pct(item['refusal_rate'])}) | "
            f"{present} | {absent} | "
            f"{fmt(item['mean_recall_context'], 2)} / {fmt(item['mean_recall_wish'], 2)} | "
            f"{item['substantive_with_literal_hit']}/{item['substantive_with_novel_literals']} | "
            f"{item['informative']} ({_pct(item['informative_rate_of_substantive'])} of "
            f"substantive) | {item['with_unsupported_literal']} "
            f"({item['tasks_with_unsupported_literal']} tasks) | "
            f"{item['with_unsupported_exception']} |"
        )

    constraint_refusals = (
        af["H3"]["by_category"].get("constraints", {}).get("refusals_with_field_present", 0)
    )
    absent_unsupported = af["H3"]["overall"][
        "substantive_with_field_absent_and_unsupported_literal"
    ]
    lines.append(audit_row("H3 all", af["H3"]["overall"]))
    for name, item in af["H3"]["by_category"].items():
        lines.append(audit_row(f"H3 {name}", item))
    lines.append(audit_row("H2 all", af["H2"]["overall"], labelled=False))
    sens = af["H3"]["overall"]["informative_by_threshold"]
    lines += [
        "",
        "Informative H3 answers at recall thresholds "
        + ", ".join(f"{k}: {v}" for k, v in sens.items())
        + f". H3 answers repeat across samples (stakeholder at temperature 0): "
        f"{af['H3']['distinct_task_category_answers']} distinct (task, category, answer) "
        f"triples among {af['H3']['overall']['answers']} answers. For H2, novelty is "
        "measured against all deleted fields together.",
        "",
        (
            "What the deleted fields contain (pilot tasks with the field; novel = absent from the "
            "H0 prompt):"
        ),
        "",
        "| field | tasks | mean novel tokens | no novel tokens | with novel literals |",
        "| --- | --- | --- | --- | --- |",
        *[
            f"| {name} | {item['tasks_with_field']} | {fmt(item['mean_novel_tokens'], 1)} | "
            f"{item['tasks_without_novel_tokens']} | {item['tasks_with_novel_literals']} |"
            for name, item in af["fields"].items()
        ],
        "",
        (
            f"{af['fields']['constraints']['library_list_only']} of "
            f"{af['fields']['constraints']['tasks_with_field']} constraints fields are only a "
            "`Requirements:` module list (the stub already imports these modules); "
            f"{af['constraints_refusals_with_library_only_field']} of the "
            f"{constraint_refusals} H3 constraints refusals with the field present are on "
            "such tasks. "
            f"Substantive H3 answers to a category whose L0 field is empty: "
            f"{af['H3']['overall']['substantive_with_field_absent']}, of which "
            f"{absent_unsupported} carry a "
            "literal that is not found in L0 (the others have no unsupported literal; this does not "
            "establish where their content comes from)."
        ),
        "",
        "## 3. Uptake (H3 vs DISCARD, same task and sample)",
        "",
        (
            f"- Final solutions differ in {up['final_solution_differs_h3_vs_discard']}/"
            f"{up['pairs']} "
            f"pairs ({_pct(up['final_solution_differs_rate'])}); reference: two H3 samples of the "
            f"same task differ in {up['reference_h3_sample_pairs_differ']}/"
            f"{up['reference_h3_sample_pairs']} ({_pct(up['reference_differ_rate'])}), so "
            "text difference alone does not show uptake."
        ),
        (
            f"- Paired units: both pass {up['paired_units']['both_pass']}, H3 only "
            f"{up['paired_units']['h3_only']}, DISCARD only {up['paired_units']['discard_only']}, "
            f"neither {up['paired_units']['neither']}."
        ),
        "",
        "Answer literals absent from the H0 prompt, found in the final solution:",
        "",
        "| literals | n | in H3 solution | in DISCARD solution | in H0 solution |",
        "| --- | --- | --- | --- | --- |",
    ]
    for bucket in ("all", "exception", "number", "string", "in_l0", "not_in_l0"):
        item = up["literal_uptake"].get(bucket)
        if not item:
            continue
        lines.append(
            f"| {bucket} | {item['literals']} | {item['in_h3_solution']} "
            f"({_pct(item['h3_rate'])}) | {item['in_discard_solution']} "
            f"({_pct(item['discard_rate'])}) | {item['in_h0_solution']} ({_pct(item['h0_rate'])}) |"
        )
    lines += [
        "",
        (
            "Pass@1 difference by whether the task's H3 answers were informative (majority of "
            "samples), pp with 95% paired bootstrap CI:"
        ),
        "",
        "| tasks | n | H3 - DISCARD | H3 - H0 | DISCARD - H0 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for group in ("all", "informative", "not_informative"):
        item = up["pass_conditional"][group]
        lines.append(
            f"| {group} | {item['tasks']} | {_ci(item['H3_minus_DISCARD'])} | "
            f"{_ci(item['H3_minus_H0'])} | {_ci(item['DISCARD_minus_H0'])} |"
        )
    lines += [
        "",
        "## 4. Where the gap lives",
        "",
        (
            "Tasks whose L0 has the field (rows reproduce `summary.json` by_category), split by "
            "whether the detector asked about it; pp with 95% paired bootstrap CI."
        ),
        "",
        "| group | tasks | sources | B1 | H0 | H3 | B1 - H0 | H3 - H0 | DISCARD - H0 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def gap_row(label: str, item: Mapping[str, Any]) -> str:
        if not item["tasks"]:
            return f"| {label} | 0 | — | — | — | — | — | — | — |"
        sources = ", ".join(f"{name} {count}" for name, count in item["sources"].items())
        return (
            f"| {label} | {item['tasks']} | {sources} | {_pct(item['B1'])} | {_pct(item['H0'])} | "
            f"{_pct(item['H3'])} | {_ci(item['B1_minus_H0'])} | {_ci(item['H3_minus_H0'])} | "
            f"{_ci(item['DISCARD_minus_H0'])} |"
        )

    lines.append(gap_row("all tasks", gap["all"]))
    for name, item in gap["by_category"].items():
        lines.append(gap_row(name, item))
        lines.append(gap_row(f"{name}, asked", item["asked"]))
        lines.append(gap_row(f"{name}, not asked", item["not_asked"]))
    for source, item in gap["by_source"].items():
        lines.append(gap_row(f"source {source}", item))
    lines += ["", "## Examples (verbatim, clipped)", ""]
    for example in report["examples"]:
        lines.append(f"**{example['title']}** — `{example['unit']}`")
        lines.append("")
        if example["question"]:
            lines.append(f"- Question ({example['category']}): {example['question']}")
        lines.append(f"- Answer: {_quote_inline(example['answer'])}")
        if example["l0_field"] is not None:
            lines.append(f"- L0 field: {_quote_inline(example['l0_field'] or '(empty)')}")
        if example["literal_hits"]:
            lines.append(f"- Novel L0 literals quoted: {', '.join(example['literal_hits'])}")
        if example["answer_literals_in_l0"] and example["question"]:
            lines.append(
                "- Answer literals found somewhere in L0: "
                + ", ".join(example["answer_literals_in_l0"])
            )
        if example["unsupported_token_share"] is not None:
            lines.append(
                "- Share of answer content words absent from L0 and the question: "
                f"{fmt(example['unsupported_token_share'], 2)}"
            )
        if example["unsupported_literals"]:
            lines.append(
                "- Literals not in L0 or the question: "
                + ", ".join(example["unsupported_literals"])
            )
        lines.append("")
    lines += [
        "## Limitations",
        "",
        (
            "- Token recall is lexical: it credits answers that reuse the field's words and misses "
            "faithful paraphrase; stopword and header lists are fixed by hand."
        ),
        (
            "- Invented prose rules (e.g. an empty-input rule) contain no literal and are not "
            "caught by the unsupported-literal flag; the unsupported-token share catches them "
            "only roughly, because ordinary paraphrase also uses words absent from L0 (mean "
            f"{fmt(af['H3']['overall']['mean_unsupported_token_share'], 2)} over substantive H3 "
            "answers)."
        ),
        (
            "- Literal matching is exact (strings case-sensitive, numbers and exceptions on word "
            "boundaries); single-digit numbers are ignored. An unsupported literal is a flag for "
            "inspection, not proof of an invented requirement (it may be an innocuous "
            "illustration)."
        ),
        "- H2 categories come from keyword rules; they are a heuristic, not validated labels.",
        (
            "- The generator samples at temperature 0.7, so solution text differs between any two "
            "units; literal presence in DISCARD/H0 solutions is the control for chance use."
        ),
        (
            "- 100 tasks with 3 samples each; subgroup intervals are wide and the analysis is "
            "descriptive and post hoc, not preregistered."
        ),
        "",
    ]
    return "\n".join(lines)


def _quote_inline(text: str) -> str:
    """Render multi-line verbatim text inside a single Markdown list item."""
    return "`" + str(text).replace("`", "'").replace("\n", " ⏎ ") + "`"


def run(run_dir: Path, tasks_path: Path, output_dir: Path) -> dict[str, Any]:
    """Run the analysis and write ``clarification.json`` and ``.md`` to ``output_dir``."""
    report = analyse(run_dir, tasks_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "clarification.json").write_text(dumps_deterministic(report), encoding="utf-8")
    (output_dir / "clarification.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)
    run(args.run_dir, args.tasks, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
