"""R0 pipeline: pinned download, parse, validate, split, level construction, artifacts.

Run with ``make levels`` or ``PYTHONPATH=src python -m wishrec.build``.  The committed
artifacts are ``results/levels/tasks.jsonl``, ``manifest.json`` and ``stats.json``; hidden
tests and canonical solutions are written to the committed ``data/derived/levels/`` (or to
``<out>/derived`` when ``--out`` points elsewhere).

The build refuses to overwrite an existing ``tasks.jsonl`` whose split assignment would
change: validation outcomes depend on the environment, and a different valid-task set
reshuffles each source, which would silently move held-out tasks into train or the pilot.
Pass ``--allow-resplit`` to accept a new split deliberately.  ``--split-version 2`` selects
the stable per-task split (see ``wishrec.split``); the version is recorded in the manifest,
and rebuilding an existing output with a different version also needs ``--allow-resplit``.

``--protocol v2`` parses with parser protocol v2 (see ``wishrec.parse``).  A build that is not
plain v1 records its parser protocol and the full set of validated task keys in the manifest;
``--validated-from <manifest>`` feeds that set back in so a rebuild on another machine
reproduces the same tasks without re-running validation (``make levels-v2`` writes
``results/levels-v2/``).  A default v1 build writes exactly the committed layout.

``--pinned-pilot <path>`` (split version 2 only) pins the pilot: the listed tasks are kept
when valid, assigned to the pilot split and kept out of the other splits, so a v2 build can
re-run the very tasks of an earlier build.  Pinned tasks that fail to parse or validate are
dropped, the pilot is backfilled by the stable hash order, and the manifest records the
pinned file, its SHA-256 and every dropped key with the reason.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__
from .artifacts import (
    check_records,
    sha256_text,
    task_record,
    write_atomic_json,
    write_jsonl,
)
from .config import (
    CACHE_DIR,
    DATA_DIR,
    DEFAULT_PARSE_PROTOCOL,
    DEFAULT_VISIBLE_TESTS,
    DERIVED_DIR,
    FIELD_KEYS,
    IMPORT_TO_DISTRIBUTION,
    LEVELS,
    LEVELS_DIR,
    PARSE_PROTOCOLS,
    PARSER_VERSION,
    PIPELINE_VERSION,
    REPO_ROOT,
    SOURCE_ORDER,
    SOURCES,
    SPLIT_ORDER,
    SPLIT_SEED,
    SPLIT_SIZES,
    TARGET_MAIN_TASKS,
    TARGET_PILOT_TASKS,
    TARGET_TASKS,
    VALIDATOR_VERSION,
    VISIBLE_TEST_MODES,
)
from .datasets import download_sources, load_raw_rows
from .materialize import write_task_files
from .parse import ParsedTask, ParseProtocol, parse_task
from .split import (
    DEFAULT_SPLIT_VERSION,
    SPLIT_VERSIONS,
    assign_splits,
    classify_pinned,
    select_kept,
)
from .validate import ValidationResult, environment_info, validate_all


def utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string with second precision."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def git_info() -> dict[str, Any]:
    """Return the current commit, branch and dirty flag; empty values outside a git repo."""

    def _git(*args: str) -> str:
        try:
            return subprocess.check_output(
                ["git", *args], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "commit": commit,
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status),
    }


def portable_detail(detail: str) -> str:
    """Strip local absolute paths from exclusion evidence before committing it.

    Tracebacks captured during validation name the temporary workspace, the virtual
    environment and the interpreter.  They are useful evidence but must not leak the
    machine layout of the run that produced the cache, so the committed manifest keeps
    the traceback with stable placeholders instead.
    """
    if not detail:
        return ""
    text = re.sub(r"/[^\s\"']*/wishrec-validate-[^/\s\"']+", "<workspace>", detail)
    # Pytest reprs can truncate a path (".../folders/[90 chars]") before the random
    # workspace suffix is visible, so cover the platform temp roots directly as well.
    text = re.sub(r"/(?:private/)?var/folders/[^\s\"')]*", "<workspace>", text)
    # A path-scrubbing regex, not a temporary file, so the bandit rule does not apply.
    text = re.sub(r"/tmp/[^\s\"')]*", "<workspace>", text)  # noqa: S108
    text = re.sub(
        r"/[^\s\"']*/\.venv/lib/(python[\d.]+)/site-packages",
        r"<venv>/lib/\1/site-packages",
        text,
    )
    text = re.sub(r"/[^\s\"']*/\.local/share/uv/python/[^/\s\"']+", "<python>", text)
    return text.replace(str(Path.home()), "~")


def _parse_all(
    rows: dict[str, list[dict]],
    *,
    visible_tests: str = DEFAULT_VISIBLE_TESTS,
    protocol: ParseProtocol = DEFAULT_PARSE_PROTOCOL,
) -> tuple[list, list[dict]]:
    parsed = []
    exclusions = []
    for source in SOURCE_ORDER:
        source_rows = rows[source]
        source_parsed = 0
        for row in source_rows:
            source_task_id = str(row.get("task_id", ""))
            try:
                task = parse_task(source, row, visible_tests=visible_tests, protocol=protocol)
            except Exception as exc:  # noqa: BLE001 - exclusion is the contract
                exclusions.append(
                    {
                        "key": f"{source}/{source_task_id}",
                        "source": source,
                        "source_task_id": source_task_id,
                        "stage": "parse",
                        "exception": type(exc).__name__,
                        "missing_library": "",
                        "reason": str(exc).strip() or type(exc).__name__,
                    }
                )
                continue
            parsed.append(task)
            source_parsed += 1
        print(f"parsed {source}: {source_parsed}/{len(source_rows)}", flush=True)
    return parsed, exclusions


def _presence_block(tasks: list) -> dict:
    """Field-presence counts and rates, overall and per source."""

    def count(tasks_subset: list) -> dict:
        counts = dict.fromkeys(FIELD_KEYS, 0)
        for task in tasks_subset:
            presence = task.fields_present
            for field in FIELD_KEYS:
                counts[field] += int(presence[field])
        n = len(tasks_subset)
        return {
            "denominator": n,
            "counts": counts,
            "rates": {field: round(counts[field] / n, 6) if n else None for field in FIELD_KEYS},
        }

    result = count(tasks)
    result["by_source"] = {
        source: count([task for task in tasks if task.source == source]) for source in SOURCE_ORDER
    }
    return result


def _level_char_stats(records: list[dict]) -> dict:
    result: dict = {"overall": {}, "by_source": {}}
    for level in LEVELS:
        lengths = [record["meta"]["level_chars"][level] for record in records]
        result["overall"][level] = {
            "min": min(lengths),
            "median": statistics.median(lengths),
            "mean": round(statistics.fmean(lengths), 1),
            "max": max(lengths),
        }
    for source in SOURCE_ORDER:
        source_records = [record for record in records if record["source"] == source]
        result["by_source"][source] = (
            {
                level: {
                    "min": min(record["meta"]["level_chars"][level] for record in source_records),
                    "mean": round(
                        statistics.fmean(
                            record["meta"]["level_chars"][level] for record in source_records
                        ),
                        1,
                    ),
                    "max": max(record["meta"]["level_chars"][level] for record in source_records),
                }
                for level in LEVELS
            }
            if source_records
            else {}
        )
    return result


def _library_stats(records: list[dict], exclusions: list[dict]) -> dict:
    modules: Counter[str] = Counter()
    distributions: Counter[str] = Counter()
    by_source: dict[str, Counter[str]] = {source: Counter() for source in SOURCE_ORDER}
    for record in records:
        for module in record["requirements"]:
            modules[module] += 1
            distributions[IMPORT_TO_DISTRIBUTION.get(module, module)] += 1
            by_source[record["source"]][module] += 1
    missing = Counter(item["missing_library"] for item in exclusions if item.get("missing_library"))
    return {
        "kept": dict(sorted(modules.items())),
        "distributions": dict(sorted(distributions.items())),
        "by_source": {
            source: dict(sorted(counter.items()))
            for source, counter in by_source.items()
            if counter
        },
        "missing_libraries": dict(sorted(missing.items())),
    }


def _bigcodebench_raises(rows: dict[str, list[dict]], valid_tasks: list) -> dict:
    nonempty = 0
    for row in rows["bigcodebench"]:
        try:
            doc = json.loads(row["doc_struct"])
        except (TypeError, json.JSONDecodeError, KeyError):
            continue
        if isinstance(doc, dict) and any(str(item).strip() for item in doc.get("raises") or []):
            nonempty += 1
    valid_positive = sum(
        1
        for task in valid_tasks
        if task.source == "bigcodebench" and task.fields_present["error_behaviour"]
    )
    return {
        "expected_rows_with_raises": 296,
        "rows_with_raises": nonempty,
        "matched_expected": nonempty == 296,
        "valid_tasks_with_error_behaviour": valid_positive,
    }


def _exclusion_summary(exclusions: list[dict]) -> dict:
    by_stage = Counter(item["stage"] for item in exclusions)
    by_source = Counter(item["source"] for item in exclusions)
    by_exception = Counter(item.get("exception") or "unknown" for item in exclusions)
    return {
        "total": len(exclusions),
        "by_stage": dict(sorted(by_stage.items())),
        "by_source": dict(sorted(by_source.items())),
        "by_exception": dict(sorted(by_exception.items())),
        "missing_library": sum(1 for item in exclusions if item.get("missing_library")),
    }


def _write_summary(manifest: dict, stats: dict, out_dir: Path) -> None:
    counts = manifest["counts"]
    print("\n== R0 data foundation ==")
    print(f"artifact: {out_dir}")
    print(
        "rows: "
        + ", ".join(f"{source}={counts['rows'][source]}" for source in SOURCE_ORDER)
        + f" (total {counts['rows_total']})"
    )
    print(
        f"parsed {counts['parsed']}, valid {counts['valid']}, "
        f"excluded {counts['excluded']}, kept {counts['kept']}"
    )
    if counts["shortfall"]:
        print(
            f"SHORTFALL: {counts['shortfall']} tasks short of the {TARGET_TASKS}-task target",
            file=sys.stderr,
        )
    print("split:")
    for split in SPLIT_ORDER:
        by_source = stats["splits"]["split_by_source"][split]
        print(
            f"  {split}: {stats['splits']['counts'][split]} "
            f"({', '.join(f'{source}={by_source.get(source, 0)}' for source in SOURCE_ORDER)})"
        )
    print("field presence (kept):")
    for field in FIELD_KEYS:
        counts_field = stats["field_presence"]["kept"]["counts"][field]
        denominator = stats["field_presence"]["kept"]["denominator"]
        print(f"  {field}: {counts_field}/{denominator}")
    print(
        "BigCodeBench raises: "
        f"{stats['bigcodebench_raises']['rows_with_raises']} "
        f"(expected 296, matched={stats['bigcodebench_raises']['matched_expected']})"
    )
    print(f"level chars: {stats['level_chars']['overall']}")
    print(f"validation: {manifest['validation']}")
    if manifest["exclusions"]:
        print("exclusions:")
        for item in manifest["exclusions"]:
            print(
                f"  - {item['key']} [{item['stage']}] "
                f"{item.get('exception')}: {item['reason'][:160]}"
            )
    print("done")


def resolve_derived_dir(out: Path, derived: Path | None) -> Path:
    """Return where derived test files go for a build writing results to ``out``.

    An explicit ``derived`` wins.  Otherwise the committed ``data/derived/levels`` is used
    only for the default output directory; a scratch ``--out`` gets ``<out>/derived`` so it
    can never overwrite the committed derived files.
    """
    if derived is not None:
        return derived
    if Path(out).resolve() == LEVELS_DIR.resolve():
        return DERIVED_DIR
    return Path(out) / "derived"


def committed_split_version(tasks_path: Path) -> int:
    """Split version recorded in the manifest next to ``tasks_path`` (1 if not recorded).

    Manifests written before split versions existed carry no ``split_version``; they were
    all built with the original seeded-shuffle split, which is version 1.
    """
    manifest_path = tasks_path.parent / "manifest.json"
    if not manifest_path.exists():
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return int(manifest.get("split", {}).get("split_version", 1))


def make_split_stats(assigned: dict[str, list], split_info: dict, *, seed: int) -> dict[str, Any]:
    """Build the split block of ``stats.json``; the manifest adds ``split_version`` itself.

    ``split_version`` appears here only for versions other than 1, so a default (v1)
    rebuild leaves ``stats.json`` byte-identical to the committed file; an absent field
    means version 1.
    """
    block: dict[str, Any] = {
        "counts": {split: len(assigned.get(split, [])) for split in SPLIT_ORDER},
        "split_by_source": split_info["split_by_source"],
        "split_sizes": split_info["split_sizes"],
        "target_sizes": dict(SPLIT_SIZES),
        "seed": seed,
        "algorithm": split_info["algorithm"],
        "heldout_untouched": split_info["heldout_untouched"],
        "pilot_disjoint": split_info["pilot_disjoint"],
    }
    if split_info["split_version"] != 1:
        block["split_version"] = split_info["split_version"]
    return block


def check_split_unchanged(
    tasks_path: Path,
    records: list[dict[str, Any]],
    *,
    allow_resplit: bool,
    split_version: int = DEFAULT_SPLIT_VERSION,
) -> None:
    """Refuse to replace ``tasks_path`` with records whose key-to-split map differs.

    Raises ``RuntimeError`` unless ``allow_resplit`` is set.  A missing file is accepted.
    A different split version than the one committed next to ``tasks_path`` is refused
    outright: assignments from different algorithms are not comparable, and switching
    versions re-splits the held-out set.
    """
    if allow_resplit or not tasks_path.exists():
        return
    existing_version = committed_split_version(tasks_path)
    if existing_version != split_version:
        raise RuntimeError(
            f"refusing to overwrite {tasks_path}: it was built with split version "
            f"{existing_version} but this build uses split version {split_version}; "
            "switching versions re-splits the held-out set. Pass --allow-resplit to accept "
            "a new split deliberately."
        )
    existing: dict[str, str] = {}
    for line in tasks_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            existing[record["key"]] = record["split"]
    proposed = {record["key"]: record["split"] for record in records}
    if existing == proposed:
        return
    moved = sorted(
        key for key in existing.keys() & proposed.keys() if existing[key] != proposed[key]
    )
    dropped = sorted(existing.keys() - proposed.keys())
    added = sorted(proposed.keys() - existing.keys())
    leaked = sorted(
        key for key in moved if existing[key] == "heldout" or proposed[key] == "heldout"
    )
    raise RuntimeError(
        f"refusing to overwrite {tasks_path}: the split would change "
        f"({len(moved)} tasks change split, {len(leaked)} of them into or out of held-out; "
        f"{len(dropped)} dropped, {len(added)} added). This usually means validation "
        "passed a different task set in this environment; re-splitting can move held-out "
        "tasks into train or the pilot and invalidates the detector and pilot artifacts. "
        "Use wishrec.materialize to rebuild derived files for the committed split, or pass "
        "--allow-resplit to accept a new split deliberately. "
        f"Examples: moved {moved[:5]}, dropped {dropped[:5]}, added {added[:5]}"
    )


def _validation_exclusion(task: ParsedTask, result: ValidationResult) -> dict[str, Any]:
    """Return the manifest exclusion record for a task whose canonical solution failed."""
    return {
        "key": task.key,
        "source": task.source,
        "source_task_id": task.source_task_id,
        "stage": result.stage,
        "exception": result.exception,
        "missing_library": result.missing_library,
        "reason": (
            f"{result.exception}"
            + (f" (missing {result.missing_library})" if result.missing_library else "")
        ),
        "detail": portable_detail(result.detail[-1200:]),
    }


def load_validated_manifest(
    path: Path, *, protocol: str, split_version: int, visible_tests: str
) -> dict[str, Any]:
    """Load a manifest for ``--validated-from`` and check it matches the requested build.

    Validation outcomes depend on the parsed tests, so a manifest built with another parser
    protocol, split version or visible-test mode must not stand in for this build's
    validation.  Manifests written before protocols existed are v1 builds with split
    version 1.  Raises ``ValueError`` on a mismatch or when the manifest records no
    validated key set.
    """
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    parsing = manifest.get("parsing", {})
    recorded = {
        "protocol": str(parsing.get("parse_protocol", DEFAULT_PARSE_PROTOCOL)),
        "split version": int(manifest.get("split", {}).get("split_version", 1)),
        "visible tests": str(parsing.get("visible_tests", DEFAULT_VISIBLE_TESTS)),
    }
    requested = {
        "protocol": protocol,
        "split version": split_version,
        "visible tests": visible_tests,
    }
    for name, value in requested.items():
        if recorded[name] != value:
            raise ValueError(
                f"--validated-from {path}: manifest was built with {name} "
                f"{recorded[name]!r} but this build uses {value!r}"
            )
    if not isinstance(manifest.get("validated_task_keys"), list):
        raise ValueError(
            f"--validated-from {path}: manifest has no validated_task_keys; only builds "
            "that are not plain v1 record them"
        )
    return manifest


def check_validated_inputs(
    manifest: dict[str, Any], download_records: list[dict[str, Any]], *, path: Path
) -> None:
    """Check a ``--validated-from`` manifest validated the inputs this build is using.

    Matching keys are not enough: the recorded outcomes belong to specific pinned source
    files, parser code and validator code.  Raises ``ValueError`` if any of them differ,
    because the build would otherwise mark today's tests as validated without running them.
    """
    recorded_sources = {item["name"]: item["sha256"] for item in manifest.get("sources", [])}
    current_sources = {item["name"]: item["sha256"] for item in download_records}
    if recorded_sources != current_sources:
        raise ValueError(
            f"--validated-from {path}: the manifest validated different source files "
            f"({recorded_sources}) than this build uses ({current_sources})"
        )
    for name, current in (
        ("parser_version", PARSER_VERSION),
        ("validator_version", VALIDATOR_VERSION),
    ):
        if manifest.get(name) != current:
            raise ValueError(
                f"--validated-from {path}: manifest {name} {manifest.get(name)!r} "
                f"!= this build's {current!r}"
            )


def reuse_validation(
    manifest: dict[str, Any], parsed: list[ParsedTask]
) -> tuple[list[ParsedTask], list[dict[str, Any]], dict[str, Any]]:
    """Split ``parsed`` into valid tasks and validation exclusions using a recorded manifest.

    Returns ``(valid, failed exclusions, validation summary)`` where the exclusions are the
    manifest's recorded validation failures for the parsed tasks.  Every validated key must
    still parse, and every parsed task must be either validated or a recorded failure;
    anything else means the manifest and the parser disagree and raises ``ValueError``.
    """
    validated = set(manifest["validated_task_keys"])
    recorded = {item["key"]: item for item in manifest["exclusions"] if item["stage"] != "parse"}
    parsed_keys = {task.key for task in parsed}
    gone = sorted(validated - parsed_keys)
    if gone:
        raise ValueError(
            f"{len(gone)} validated tasks no longer parse, e.g. {gone[:5]}; "
            "the manifest was built with a different parser"
        )
    uncovered = sorted(parsed_keys - validated - recorded.keys())
    if uncovered:
        raise ValueError(
            f"{len(uncovered)} parsed tasks are neither validated nor a recorded validation "
            f"failure in the manifest, e.g. {uncovered[:5]}"
        )
    valid = [task for task in parsed if task.key in validated]
    failed = [dict(recorded[task.key]) for task in parsed if task.key not in validated]
    return valid, failed, dict(manifest["validation"])


def load_pinned_pilot(path: Path) -> tuple[list[str], str]:
    """Read the pinned pilot task keys from ``path``; return ``(sorted keys, sha256)``.

    The hash is taken from the same bytes the keys are parsed from, so it is the provenance
    of exactly this selection even if the file is replaced later (``--pinned-pilot`` may
    name the very ``tasks.jsonl`` the build then overwrites).

    Two formats are accepted, told apart by the first non-blank line: a levels
    ``tasks.jsonl`` (JSON objects with ``key`` and ``split``; the keys of the records whose
    split is ``pilot`` are taken) or a plain list with one task key per line (blank lines
    and ``#`` comments are ignored).  Raises ``ValueError`` for an empty selection, a
    duplicate key or a record without ``key``/``split``.
    """
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    lines = [line.strip() for line in raw.decode("utf-8").splitlines()]
    lines = [line for line in lines if line and not line.startswith("#")]
    if lines and lines[0].startswith("{"):
        keys = []
        for line in lines:
            record = json.loads(line)
            if "key" not in record or "split" not in record:
                raise ValueError(f"{path}: a record lacks a key or split field")
            if record["split"] == "pilot":
                keys.append(str(record["key"]))
    else:
        keys = lines
    if not keys:
        raise ValueError(f"{path}: no pinned pilot keys found")
    duplicates = sorted(key for key, count in Counter(keys).items() if count > 1)
    if duplicates:
        raise ValueError(f"{path}: duplicate pinned keys, e.g. {duplicates[:5]}")
    return sorted(keys), digest


def _display_path(path: Path) -> str:
    """Return ``path`` relative to the repository when inside it, else just its file name."""
    resolved = Path(path).resolve()
    if resolved.is_relative_to(REPO_ROOT):
        return str(resolved.relative_to(REPO_ROOT))
    return resolved.name


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, run the levels build and return an exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="redownload and revalidate")
    parser.add_argument("--no-download", action="store_true", help="use cached raw files")
    parser.add_argument("--workers", type=int, default=6, help="validation workers")
    parser.add_argument(
        "--visible-timeout", type=float, default=60.0, help="seconds per visible-test run"
    )
    parser.add_argument(
        "--hidden-timeout", type=float, default=180.0, help="seconds per hidden-test run"
    )
    parser.add_argument(
        "--out", type=Path, default=LEVELS_DIR, help="directory for tasks/stats/manifest"
    )
    parser.add_argument(
        "--derived",
        type=Path,
        default=None,
        help=(
            "directory for derived test files (default: data/derived/levels when --out is "
            "the default, otherwise <out>/derived)"
        ),
    )
    parser.add_argument(
        "--allow-resplit",
        action="store_true",
        help="allow replacing an existing tasks.jsonl whose split assignment would change",
    )
    parser.add_argument(
        "--split-version",
        type=int,
        choices=SPLIT_VERSIONS,
        default=DEFAULT_SPLIT_VERSION,
        help=(
            "task selection and split algorithm: 1 = seeded shuffle (the committed split); "
            "2 = stable per-task sha256 order, so adding or removing one task moves only a "
            "bounded handful of others. Recorded in the manifest; changing the version of an "
            "existing build needs --allow-resplit"
        ),
    )
    parser.add_argument(
        "--pinned-pilot",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "pin the pilot split to these tasks (needs --split-version 2): a levels "
            "tasks.jsonl (its pilot records) or a file with one task key per line. Valid "
            "pinned tasks are kept and assigned to the pilot only; invalid ones are dropped, "
            "the pilot is backfilled by the stable hash order, and the manifest records the "
            "file, its sha256 and the dropped keys"
        ),
    )
    parser.add_argument(
        "--protocol",
        choices=PARSE_PROTOCOLS,
        default=DEFAULT_PARSE_PROTOCOL,
        help=(
            "parser protocol: v1 reproduces the committed levels; v2 applies the #9 parser "
            "fixes. Recorded in the manifest of any build that is not plain v1"
        ),
    )
    parser.add_argument(
        "--validated-from",
        type=Path,
        default=None,
        metavar="MANIFEST",
        help=(
            "reuse the validated task keys and validation exclusions recorded in this "
            "manifest instead of running validation, so a rebuild on another machine "
            "reproduces the same tasks. The manifest must have the same --protocol, "
            "--split-version and --visible-tests"
        ),
    )
    parser.add_argument("--parse-only", action="store_true", help="parse and report only")
    parser.add_argument("--force-validation", action="store_true")
    parser.add_argument(
        "--visible-tests",
        choices=VISIBLE_TEST_MODES,
        default=DEFAULT_VISIBLE_TESTS,
        help=(
            "how derived visible tests treat expected results; 'full' keeps them, "
            "'inputs_only' prints the observed results (default: inputs_only, the "
            "committed protocol)"
        ),
    )
    args = parser.parse_args(argv)
    if args.pinned_pilot is not None and args.split_version != 2:
        parser.error("--pinned-pilot is only valid with --split-version 2")
    pinned_keys: list[str] | None = None
    pinned_sha256 = ""
    if args.pinned_pilot is not None:
        # Fail before any download or parsing when the pinned file is unusable.
        pinned_keys, pinned_sha256 = load_pinned_pilot(args.pinned_pilot)

    reuse_manifest: dict[str, Any] | None = None
    if args.validated_from is not None:
        # Fail before any download or parsing when the manifest cannot stand in.
        reuse_manifest = load_validated_manifest(
            args.validated_from,
            protocol=args.protocol,
            split_version=args.split_version,
            visible_tests=args.visible_tests,
        )

    # Read the repository state before any output is written: the build's own untracked
    # files would otherwise always make the manifest report a dirty tree.
    repo_state = git_info()
    started = time.monotonic()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.no_download:
        download_records = []
        for source in SOURCE_ORDER:
            from .datasets import _raw_path, sha256_file

            path = _raw_path(SOURCES[source])
            if not path.exists():
                raise FileNotFoundError(f"missing {path}; rerun without --no-download")
            digest = sha256_file(path)
            if digest != SOURCES[source].sha256:
                raise RuntimeError(f"{path}: sha256 {digest} != pinned {SOURCES[source].sha256}")
            download_records.append(
                {
                    "name": source,
                    "repo": SOURCES[source].repo,
                    "revision": SOURCES[source].revision,
                    "filename": SOURCES[source].filename,
                    "url": SOURCES[source].url,
                    "path": str(path.relative_to(DATA_DIR)),
                    "sha256": digest,
                    "bytes": path.stat().st_size,
                    "licence": SOURCES[source].licence,
                    "expected_rows": SOURCES[source].expected_rows,
                }
            )
    else:
        download_records = download_sources(force=args.force)

    if reuse_manifest is not None:
        check_validated_inputs(reuse_manifest, download_records, path=args.validated_from)

    rows = load_raw_rows()
    parsed, exclusions = _parse_all(rows, visible_tests=args.visible_tests, protocol=args.protocol)
    print(
        f"parsed {len(parsed)} tasks with {len(exclusions)} parse exclusions",
        flush=True,
    )
    if args.parse_only:
        for source in SOURCE_ORDER:
            source_tasks = [task for task in parsed if task.source == source]
            print(
                f"{source}: {len(source_tasks)} parsed, "
                f"error_behaviour={sum(t.fields_present['error_behaviour'] for t in source_tasks)}"
            )
        return 0

    if reuse_manifest is not None:
        valid, failed_exclusions, validation_summary = reuse_validation(reuse_manifest, parsed)
        validation_summary["reused_from"] = {
            "manifest": _display_path(args.validated_from),
            "sha256": sha256_text(args.validated_from.read_text(encoding="utf-8")),
        }
        failed = failed_exclusions
        exclusions.extend(failed_exclusions)
    else:
        results, validation_summary = validate_all(
            parsed,
            workers=args.workers,
            force=args.force or args.force_validation,
            visible_timeout=args.visible_timeout,
            hidden_timeout=args.hidden_timeout,
        )
        validation_summary["visible_timeout_seconds"] = args.visible_timeout
        validation_summary["hidden_timeout_seconds"] = args.hidden_timeout
        valid = [task for task in parsed if results[task.key].ok]
        failed_tasks = [task for task in parsed if not results[task.key].ok]
        failed = [_validation_exclusion(task, results[task.key]) for task in failed_tasks]
        exclusions.extend(failed)
    print(f"valid tasks: {len(valid)} (failed validation: {len(failed)})", flush=True)

    pinned_valid: list[str] | None = None
    pinned_dropped: list[dict[str, str]] = []
    if pinned_keys is not None:
        pinned_valid, pinned_dropped = classify_pinned(
            pinned_keys, {task.key for task in valid}, exclusions
        )
        print(
            f"pinned pilot: {len(pinned_valid)} of {len(pinned_keys)} valid, "
            f"{len(pinned_dropped)} dropped",
            flush=True,
        )
    kept, selection_info = select_kept(
        valid,
        target=TARGET_TASKS,
        seed=SPLIT_SEED,
        split_version=args.split_version,
        pinned=pinned_valid or (),
    )
    if selection_info["shortfall"]:
        print(
            f"WARNING: only {len(kept)} valid tasks available; "
            f"{selection_info['shortfall']} short of {TARGET_TASKS}",
            file=sys.stderr,
        )
    assigned, split_info = assign_splits(
        kept,
        sizes=SPLIT_SIZES,
        seed=SPLIT_SEED,
        split_version=args.split_version,
        pinned_pilot=pinned_valid,
    )
    split_of = {task.key: split for split, tasks in assigned.items() for task in tasks}
    records = [task_record(task, split_of[task.key]) for task in kept]
    records.sort(key=lambda record: record["key"])
    split_counts = check_records(records)
    if split_counts != split_info["split_sizes"]:
        raise AssertionError(f"split counts {split_counts} != {split_info['split_sizes']}")

    tasks_path = args.out / "tasks.jsonl"
    check_split_unchanged(
        tasks_path,
        records,
        allow_resplit=args.allow_resplit,
        split_version=args.split_version,
    )

    derived_dir = resolve_derived_dir(args.out, args.derived)
    derived_dir.mkdir(parents=True, exist_ok=True)
    for task in kept:
        write_task_files(task, derived_dir)
    print(f"wrote derived tasks to {derived_dir}", flush=True)

    tasks_sha = write_jsonl(tasks_path, records)

    pool_presence = _presence_block(valid)
    kept_presence = _presence_block(kept)
    exclusions_summary = _exclusion_summary(exclusions)
    library_stats = _library_stats(records, exclusions)
    raises_stats = _bigcodebench_raises(rows, valid)

    split_stats = make_split_stats(assigned, split_info, seed=SPLIT_SEED)
    if pinned_keys is not None and args.pinned_pilot is not None:
        split_stats["pinned_pilot"] = {
            "source": _display_path(args.pinned_pilot),
            "sha256": pinned_sha256,
            "requested": len(pinned_keys),
            "kept": split_info["pinned_pilot"]["pinned"],
            "backfilled": split_info["pinned_pilot"]["backfilled"],
            "dropped": pinned_dropped,
        }
    counts = {
        "rows": {source: len(rows[source]) for source in SOURCE_ORDER},
        "rows_total": sum(len(rows[source]) for source in SOURCE_ORDER),
        "parsed": len(parsed),
        "excluded": len(exclusions),
        "valid": len(valid),
        "kept": len(kept),
        "unused": len(valid) - len(kept),
        "shortfall": selection_info["shortfall"],
        "target": TARGET_TASKS,
        "main_target": TARGET_MAIN_TASKS,
        "pilot_target": TARGET_PILOT_TASKS,
    }
    stats = {
        "counts": counts,
        "splits": split_stats,
        "field_presence": {
            "kept": kept_presence,
            "pool": pool_presence,
        },
        "bigcodebench_raises": raises_stats,
        "exclusions": exclusions_summary,
        "library_requirements": library_stats,
        "level_chars": _level_char_stats(records),
        "validation": validation_summary,
        "notes": [
            (
                "L3 is the whole prose intent block (all docstring prose before the examples). "
                "LM smoothing of the wish is deferred to R1/R2 because R0 has a $0 API budget "
                "and no GPU; levels are the mechanical field-deletion baseline."
            ),
            (
                "Hidden tests and canonical solutions live in data/derived/levels/ (gitignored) "
                "and are regenerated by make levels; tasks.jsonl records their SHA-256."
            ),
            (
                "The 300 held-out tasks are never used for detector training, calibration, "
                "threshold selection or the pilot."
            ),
            (
                "BigCodeBench tasks with fewer than three unittest methods are excluded because "
                "the milestone requires three visible tests."
            ),
        ],
    }
    stats_path = args.out / "stats.json"
    write_atomic_json(stats_path, stats)
    stats_sha = sha256_text(stats_path.read_text(encoding="utf-8"))

    # A default v1/v1 build keeps the committed manifest layout; anything else also records
    # the parser protocol and the validated key set that ``--validated-from`` consumes.
    plain_v1 = args.protocol == "v1" and args.split_version == 1
    parsing_block = {"visible_tests": args.visible_tests}
    if args.protocol != "v1":
        parsing_block["parse_protocol"] = args.protocol

    manifest = {
        "schema_version": 1,
        "phase": "R0",
        "title": "R0: scaffold + 1,000-task data foundation",
        "created_at": utc_now(),
        "pipeline_version": PIPELINE_VERSION,
        "package_version": __version__,
        "parser_version": PARSER_VERSION,
        "validator_version": VALIDATOR_VERSION,
        "parsing": parsing_block,
        "git": repo_state,
        "environment": environment_info(),
        "sources": download_records,
        "counts": counts,
        "selection": {
            key: value for key, value in selection_info.items() if key != "unused_task_keys"
        },
        "unused_task_keys": selection_info["unused_task_keys"],
        "split": {**split_stats, "split_version": split_info["split_version"]},
        "field_presence_pool": pool_presence,
        "field_presence_kept": kept_presence,
        "exclusions": exclusions,
        "validation": validation_summary,
        "l3": {
            "smoothing": "none",
            "reason": "$0 API budget in R0; L3 is the raw intent sentence",
            "smoothed_by": None,
        },
        "artifacts": {
            "tasks_sha256": tasks_sha,
            "stats_sha256": stats_sha,
            "task_count": len(records),
            "derived_dir": (
                str(derived_dir.resolve().relative_to(REPO_ROOT))
                if derived_dir.resolve().is_relative_to(REPO_ROOT)
                else str(derived_dir)
            ),
        },
        "notes": stats["notes"],
    }
    if not plain_v1:
        manifest["validated_task_keys"] = sorted(task.key for task in valid)
    manifest_path = args.out / "manifest.json"
    write_atomic_json(manifest_path, manifest)

    _write_summary(manifest, stats, args.out)
    print(f"elapsed: {time.monotonic() - started:.0f}s")
    if selection_info["shortfall"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
