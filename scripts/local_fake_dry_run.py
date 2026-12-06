#!/usr/bin/env python3
"""Local fake-endpoint dry run of the Colab harness path.

This script is the local counterpart of ``notebooks/colab_a100_vllm.ipynb`` (v1, the
default) and of the r3 (v2) Colab run (``--levels results/levels-v2``).  It runs the same
pipeline against an in-process OpenAI-compatible fake endpoint instead of vLLM, using the
real committed 100-task pilot split, the real derived hidden tests and the real
Qwen3-Embedding encoder (CPU; download/cache only, no GPU):

0. levels check: every committed task's derived files exist and match their hashes;
1. endpoint probe (native tool calls and JSON text fallback);
2. L3 smoothing of the 500 detector-train and 100 pilot wishes;
3. detector refit on the smoothed train wishes;
4. a 5-task x 9-condition dry run over two config-stable shards;
5. the aggregate pilot report (pass@1, recovery, per-category recovery, failure buckets);
6. the paired task-level bootstrap over the dry-run results.

For the r3 (v2) path add ``--levels results/levels-v2 --run-id r3-local-dry-run
--samples 3 --output-dir .local-dry-run-r3``.

``--heldout`` dry-runs the preregistered r4 path instead (``docs/preregistration-heldout.md``,
``notebooks/colab_a100_r4_heldout.ipynb``) on ``--tasks`` held-out HumanEval+/MBPP+ tasks:
held-out smoothing behind the preregistration, the frozen v2 detector (no refit),
``run_final`` with the five preregistered conditions and seed, the report and the frozen
confirmatory analysis.  The fake endpoint writes a constant stub, so every pass rate is 0 by
construction; this is the plumbing check the preregistration allows, not a result:

    PYTHONPATH=src .venv/bin/python scripts/local_fake_dry_run.py --heldout \
        --levels results/levels-v2 --samples 3 --output-dir .local-dry-run-r4

``--model-swap`` dry-runs the exploratory r5 path (``notebooks/colab_a100_r5_model_swap.ipynb``)
on ``--tasks`` pilot tasks: no smoothing (the committed r3 smoothed wishes), the frozen v2
detector (no refit), the ``runner pilot`` CLI with the five primary conditions, r3's seed and
``VLLM_MODEL`` set to ``--model``, the refusal of a model change on the same run directory,
the report and the r5-vs-r3 comparison of :mod:`wishrec.analysis.model_swap`:

    PYTHONPATH=src .venv/bin/python scripts/local_fake_dry_run.py --model-swap \
        --tasks 3 --output-dir .local-dry-run-r5

``--model-swap`` implies r3's ``--levels results/levels-v2`` and ``--samples 3`` and refuses
a conflicting value, because the comparison with r3 would refuse the run.

No GPU, paid API, vLLM server or Colab runtime is used, and nothing is written outside
``--output-dir`` (plus the gitignored encoder embedding cache).  The vLLM/Colab path itself
still has to be verified by the operator; see ``COLAB.md``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import override

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wishrec.analysis import model_swap  # noqa: E402
from wishrec.analysis.heldout_confirmatory import analyse  # noqa: E402
from wishrec.detector.train import train_detector  # noqa: E402
from wishrec.harness.bootstrap import build_bootstrap, render_markdown  # noqa: E402
from wishrec.harness.conditions import resolve_conditions  # noqa: E402
from wishrec.harness.config import EndpointConfig, sha256_file  # noqa: E402
from wishrec.harness.endpoint_check import check_endpoint  # noqa: E402
from wishrec.harness.heldout import (  # noqa: E402
    DEFAULT_PREREGISTRATION,
    FROZEN_DETECTOR,
    HELDOUT_CONDITIONS,
    HELDOUT_RUN_ID,
    HELDOUT_SEED,
    check_preregistration,
)
from wishrec.harness.llm import LLMClient  # noqa: E402
from wishrec.harness.models import LevelsSource, Task, load_tasks, resolve_levels  # noqa: E402
from wishrec.harness.report import build_report, render_report  # noqa: E402
from wishrec.harness.runner import main as runner_main  # noqa: E402
from wishrec.harness.runner import run_final, run_units  # noqa: E402
from wishrec.harness.smoothing import smooth_tasks  # noqa: E402
from wishrec.materialize import read_records, verify_derived  # noqa: E402

SOLUTION = "def solution(*args, **kwargs):\n    return None\n"

#: The exploratory r5 model swap: the swapped model and the r3 inputs it holds fixed.
SWAP_MODEL = "Qwen/Qwen3-14B-AWQ"
SWAP_BASELINE_RUN = Path("results/runs/r3-pilot")
SWAP_SMOOTHED = SWAP_BASELINE_RUN / "smoothing" / "wishes.jsonl"
SWAP_DETECTOR = Path("results/detector-smoothed-v2/model.json")
SWAP_SEED = 20261121
#: r3's levels artifact and sample count, which ``--model-swap`` implies.
SWAP_LEVELS = Path("results/levels-v2")
SWAP_SAMPLES = 3


def _usage(prompt: int = 12, completion: int = 6) -> dict:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


def _completion(*, content: str = "", tool_calls: list[tuple[str, dict]] | None = None) -> dict:
    tool_calls = tool_calls or []
    return {
        "id": "chatcmpl-local-dry-run",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "fake",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "id": f"call-{index}",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments),
                            },
                        }
                        for index, (name, arguments) in enumerate(tool_calls)
                    ],
                },
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": _usage(),
    }


def _first_tool(payload: dict) -> tuple[str, dict] | None:
    for schema in payload.get("tools") or []:
        function = schema.get("function") or {}
        name = function.get("name")
        if not name:
            continue
        if name == "write_file":
            return name, {"path": "solution.py", "content": SOLUTION}
        if name == "ask_stakeholder":
            return name, {"question": "What should the function do?"}
        if name == "echo":
            return name, {"value": "ok"}
    return None


def _fake_response(payload: dict) -> dict:
    messages = payload.get("messages") or []
    system = str(messages[0].get("content", "")) if messages else ""
    if "Rewrite the following wish" in system:
        wish = str(messages[-1].get("content", "")).strip()
        return _completion(content=f"A user asks: {wish}")
    if "You are the stakeholder" in system:
        return _completion(content="The function should be deterministic.")
    if "reviewing an implementation" in system:
        return _completion(content="OK")
    if "## Tool protocol (text fallback)" in system:
        if any(message.get("role") == "tool" for message in messages):
            return _completion(content=json.dumps({"tool": "finish"}))
        if "echo" in system:
            return _completion(content=json.dumps({"tool": "echo", "arguments": {"value": "ok"}}))
        return _completion(
            content=json.dumps(
                {
                    "tool": "write_file",
                    "arguments": {
                        "path": "solution.py",
                        "content": SOLUTION,
                    },
                }
            )
        )
    if payload.get("tools"):
        if any(message.get("role") == "tool" for message in messages):
            return _completion(content="Done.")
        call = _first_tool(payload)
        if call is not None:
            return _completion(tool_calls=[call])
        return _completion(content="Done.")
    return _completion(content=f"```python\n{SOLUTION}```")


class FakeEndpoint:
    """In-process OpenAI-compatible HTTP endpoint that records every request.

    Use it as a context manager: entering starts a threaded server on an ephemeral
    localhost port, and exiting shuts it down.
    """

    def __init__(self) -> None:
        self.requests: list[dict] = []
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, payload: dict) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path.rstrip("/").endswith("/models"):
                    self._send(
                        {
                            "object": "list",
                            "data": [{"id": "fake", "object": "model", "created": 1}],
                        }
                    )
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or 0)
                payload = json.loads(self.rfile.read(length) or b"{}")
                endpoint.requests.append(payload)
                self._send(_fake_response(payload))

            @override
            def log_message(self, fmt: str, *args: object) -> None:
                """Silence the per-request access log."""

        self._handler = Handler
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> FakeEndpoint:
        server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self._server = server
        self._thread = thread
        return self

    def __exit__(self, *exc: object) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

    @property
    def base_url(self) -> str:
        """Return the ``/v1`` base URL of the running server."""
        if self._server is None:
            raise RuntimeError("FakeEndpoint is not running; use it as a context manager")
        return f"http://127.0.0.1:{self._server.server_port}/v1"


def _pilot_tasks(limit: int, levels: LevelsSource, *, split: str = "pilot") -> list[Task]:
    tasks = load_tasks(
        split=split,
        tasks_path=levels.tasks_path,
        derived_root=levels.derived_root,
        require_derived=True,
    )
    # Prefer the two stdlib-only sources so the dry run does not need the pinned
    # BigCodeBench validation library set; fall back to any pilot task.
    simple = [task for task in tasks if task.source in ("humanevalplus", "mbppplus")]
    chosen = (simple + [task for task in tasks if task not in simple])[:limit]
    if len(chosen) < limit:
        raise SystemExit(f"{split} split has only {len(chosen)} tasks")
    return chosen


def _heldout_dry_run(args: argparse.Namespace, levels: LevelsSource, config: EndpointConfig) -> int:
    """Stages 2-6 of the preregistered held-out path, against the running fake endpoint."""
    out = args.output_dir
    tasks = _pilot_tasks(args.tasks, levels, split="heldout")
    levels_sha256 = sha256_file(levels.tasks_path)
    detector_sha256 = sha256_file(FROZEN_DETECTOR)
    identity = check_preregistration(
        args.preregistration,
        run_id=HELDOUT_RUN_ID,
        levels_sha256=levels_sha256,
        detector_sha256=detector_sha256,
    )
    print(f"preregistration {args.preregistration}: sha256 {identity['sha256']}")

    print(f"== 2. held-out smoothing ({len(tasks)} tasks, behind the preregistration)")
    artifact = smooth_tasks(
        tasks,
        LLMClient(config, temperature=0.0),
        out / "smoothing",
        workers=args.smoothing_workers,
        levels=levels,
        preregistration=identity,
    )
    print(f"smoothing records: {len(artifact.records)} (splits {artifact.splits})")

    print(f"== 3. frozen detector (no refit): {FROZEN_DETECTOR} sha256 {detector_sha256}")

    conditions = resolve_conditions(list(HELDOUT_CONDITIONS))
    print(
        f"== 4. runner final: {len(tasks)} held-out tasks x {len(conditions)} conditions x "
        f"{args.samples} samples, seed {HELDOUT_SEED} ({args.shards} shards): "
        f"{[task.key for task in tasks]}"
    )
    run_dir = out / "run"
    for shard in range(args.shards):
        result = run_final(
            tasks=tasks,
            conditions=conditions,
            run_id=HELDOUT_RUN_ID,
            output_dir=run_dir,
            preregistration=args.preregistration,
            detector_path=FROZEN_DETECTOR,
            detector_sha256=detector_sha256,
            smoothing_path=out / "smoothing" / "wishes.jsonl",
            levels=levels,
            samples=args.samples,
            seed=HELDOUT_SEED,
            workers=args.workers,
            shard=shard,
            shards=args.shards,
            progress=lambda _message: None,
        )
        print(
            f"   shard {shard + 1}/{args.shards}: units {result['summary']['units']}/"
            f"{result['summary']['planned_units']} status={result['manifest']['status']}"
        )
    manifest = result["manifest"]
    print(
        f"manifest: preregistration {manifest['config']['preregistration']['sha256']}, "
        f"detector file {manifest['detector_file_sha256']}, split {manifest['config']['split']}"
    )
    try:
        run_final(
            tasks=tasks,
            conditions=conditions,
            run_id=HELDOUT_RUN_ID,
            output_dir=run_dir,
            preregistration=args.preregistration,
            detector_path=FROZEN_DETECTOR,
            detector_sha256=detector_sha256,
            smoothing_path=out / "smoothing" / "wishes.jsonl",
            levels=levels,
            samples=args.samples,
            force=True,
            progress=lambda _message: None,
        )
    except RuntimeError as exc:
        print(f"--force on the existing run is refused: {str(exc)[:80]}...")
    else:
        raise SystemExit("runner final accepted --force on an existing held-out run")

    print("== 5. aggregate report")
    summary = build_report([run_dir], tasks_path=levels.tasks_path)
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "report.md").write_text(render_report(summary), encoding="utf-8")
    print(
        f"units {summary['completed_units']}/{summary['expected_units']}, "
        f"held-out tasks {summary['heldout_tasks_used']}"
    )

    print("== 6. preregistered confirmatory analysis")
    analysis = analyse(
        run_dir / "results.jsonl", expected_tasks=len(tasks), expected_samples=args.samples
    )
    (run_dir / "confirmatory.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print({item["name"]: item["decision"] for item in analysis["primary"]})
    if not summary["complete"] or summary["heldout_tasks_used"] != len(tasks):
        print("ERROR: the held-out dry run is incomplete")
        return 1
    print("OK: the preregistered held-out path completed with the fake endpoint; no GPU was used")
    return 0


def _repo_relative(path: Path) -> str:
    """Return ``path`` relative to the working directory when possible (as the notebook does)."""
    absolute = (REPO_ROOT / path).resolve()
    try:
        return str(absolute.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(absolute)


def _model_swap_dry_run(args: argparse.Namespace, levels: LevelsSource) -> int:
    """Stages 2-6 of the exploratory r5 path, against the running fake endpoint."""
    out = args.output_dir
    tasks = _pilot_tasks(args.tasks, levels)
    keys = [task.key for task in tasks]
    smoothed = _repo_relative(SWAP_SMOOTHED)
    detector = _repo_relative(SWAP_DETECTOR)
    baseline_config = json.loads(
        (REPO_ROOT / SWAP_BASELINE_RUN / "manifest.json").read_text(encoding="utf-8")
    )["config"]

    print(
        f"== 2. no smoothing: committed r3 wishes {smoothed} sha256 {sha256_file(Path(smoothed))}"
    )
    print(f"== 3. no refit: frozen detector {detector} sha256 {sha256_file(Path(detector))}")

    conditions = list(model_swap.SWAP_CONDITIONS)
    run_dir = out / "run"
    print(
        f"== 4. runner pilot: {len(keys)} pilot tasks x {len(conditions)} conditions x "
        f"{args.samples} samples, seed {SWAP_SEED}, VLLM_MODEL={args.model} "
        f"({args.shards} shards): {keys}"
    )

    def pilot(shard: int) -> int:
        argv = [
            "pilot",
            *("--run-id", args.run_id, "--levels", str(levels.tasks_path.parent)),
            *(["--derived", str(args.derived)] if args.derived else []),
            *("--tasks", *keys, "--conditions", *conditions),
            *("--samples", str(args.samples), "--seed", str(SWAP_SEED)),
            *("--workers", str(args.workers), "--shards", str(args.shards)),
            *("--shard", str(shard), "--smoothed", smoothed, "--detector", detector),
            *("--output", str(run_dir)),
        ]
        with (
            open(out / "runner.log", "a", encoding="utf-8") as log,
            contextlib.redirect_stdout(log),
        ):
            return runner_main(argv)

    for shard in range(args.shards):
        pilot(shard)
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        print(
            f"   shard {shard + 1}/{args.shards}: units {summary['units']}/"
            f"{summary['planned_units']} status={summary['status']}"
        )
    config = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))["config"]
    checks = {
        "generator model": config["generator"]["model"] == args.model,
        "frontier model": config["frontier"]["model"] == args.model,
        "smoothing = r3": config["smoothing"] == baseline_config["smoothing"],
        "detector = r3": config["detector"]["sha256"] == baseline_config["detector"]["sha256"],
        "seed = r3": config["seed"] == baseline_config["seed"],
        "conditions": config["conditions"] == conditions,
    }
    print(f"manifest: generator {config['generator']['model']}; checks {checks}")
    if not all(checks.values()):
        print("ERROR: the r5 run config is not r3's design with the model swapped")
        return 1

    os.environ["VLLM_MODEL"] = baseline_config["generator"]["model"]
    try:
        pilot(0)
    except RuntimeError as exc:
        print(f"a model change on the existing run is refused: {str(exc)[:70]}...")
    else:
        raise SystemExit("runner pilot resumed the r5 run under a different model")
    finally:
        os.environ["VLLM_MODEL"] = args.model

    print("== 5. aggregate report")
    summary = build_report([run_dir], tasks_path=levels.tasks_path)
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "report.md").write_text(render_report(summary), encoding="utf-8")
    print(
        f"units {summary['completed_units']}/{summary['expected_units']}, "
        f"held-out tasks {summary['heldout_tasks_used']}"
    )

    print("== 6. model-swap comparison with r3 on the same tasks")
    analysis = model_swap.analyse(
        run_dir / "results.jsonl",
        REPO_ROOT / SWAP_BASELINE_RUN / "results.jsonl",
        resamples=args.resamples,
    )
    analysis_dir = out / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    (analysis_dir / "model_swap.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (analysis_dir / "model_swap.md").write_text(
        model_swap.render_markdown(analysis), encoding="utf-8"
    )
    print(
        f"paired tasks {analysis['tasks']}; held fixed "
        f"{sorted(field for field, item in analysis['held_fixed'].items() if item.get('equal'))}"
    )
    for name, item in analysis["pass_at_1"].items():
        print(
            f"   {name}: r3 {item['baseline']:.3f}, r5 {item['run']:.3f}, "
            f"difference {item['difference']:+.3f} [{item['ci_low']:+.3f}, {item['ci_high']:+.3f}]"
        )
    if not summary["complete"] or summary["heldout_tasks_used"]:
        print("ERROR: the model-swap dry run is incomplete or touched held-out tasks")
        return 1
    print("OK: the r5 model-swap path completed with the fake endpoint; no GPU was used")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the dry-run arguments.

    ``--model-swap`` implies the r5 design, which is r3's: ``--levels results/levels-v2``
    and ``--samples 3`` (the pilot split, seed 20261121 and the five primary conditions are
    fixed by the model-swap path).  An explicit conflicting ``--levels`` or ``--samples`` is
    refused here, because the r5-vs-r3 comparison would refuse the run after its compute.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / ".local-dry-run")
    parser.add_argument(
        "--levels",
        type=Path,
        default=None,
        help="levels artifact, e.g. results/levels-v2 (default: results/levels)",
    )
    parser.add_argument(
        "--derived",
        type=Path,
        default=None,
        help="derived-test root (default: the levels manifest's artifacts.derived_dir)",
    )
    parser.add_argument("--run-id", default="r2-local-dry-run")
    parser.add_argument("--tasks", type=int, default=5)
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help=f"samples per task (default 1; {SWAP_SAMPLES} with --model-swap)",
    )
    parser.add_argument("--resamples", type=int, default=2000, help="bootstrap resamples")
    parser.add_argument("--shards", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoothing-workers", type=int, default=4)
    parser.add_argument(
        "--skip-detector",
        action="store_true",
        help="reuse the committed R1 detector instead of the real CPU refit",
    )
    parser.add_argument(
        "--heldout",
        action="store_true",
        help="dry-run the preregistered held-out path (runner final) instead of the pilot",
    )
    parser.add_argument(
        "--model-swap",
        action="store_true",
        help="dry-run the exploratory r5 model swap (runner pilot, r3 inputs held fixed)",
    )
    parser.add_argument(
        "--model",
        default=SWAP_MODEL,
        help=f"served model name recorded by --model-swap (default {SWAP_MODEL})",
    )
    parser.add_argument(
        "--preregistration",
        type=Path,
        default=REPO_ROOT / DEFAULT_PREREGISTRATION,
        help="preregistration for --heldout (default: docs/preregistration-heldout.md)",
    )
    parser.add_argument(
        "--tool-mode",
        choices=("auto", "native", "text"),
        default="text",
        help="harness transport for the dry run (default: the JSON text fallback)",
    )
    args = parser.parse_args(argv)
    if args.model_swap and args.heldout:
        parser.error("--model-swap and --heldout are separate dry runs")
    if args.model_swap:
        swap_levels = REPO_ROOT / SWAP_LEVELS
        if args.levels is None:
            args.levels = swap_levels
        elif Path(args.levels).resolve() != swap_levels.resolve():
            parser.error(
                f"--model-swap repeats r3's design on {SWAP_LEVELS}; got --levels {args.levels} "
                "(omit --levels to use it)"
            )
        if args.samples is None:
            args.samples = SWAP_SAMPLES
        elif args.samples != SWAP_SAMPLES:
            parser.error(
                f"--model-swap repeats r3's design with {SWAP_SAMPLES} samples; got --samples "
                f"{args.samples} (omit --samples to use it)"
            )
    elif args.samples is None:
        args.samples = 1
    return args


def main(argv: list[str] | None = None) -> int:
    """Run the five dry-run stages against the fake endpoint and return an exit code."""
    args = parse_args(argv)
    started = time.time()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    levels = resolve_levels(args.levels, args.derived)
    identity = levels.identity()

    print(f"== 0. levels check: {identity['tasks_path']} (protocol {identity['parse_protocol']})")
    print(f"tasks sha256 {identity['tasks_sha256']}; derived {identity['derived_dir']}")
    derived = verify_derived(read_records(levels.tasks_path), levels.derived_root)
    if derived["missing"] or derived["mismatched"]:
        raise SystemExit(
            f"derived tests missing for {len(derived['missing'])} tasks and mismatched for "
            f"{len(derived['mismatched'])} files; run wishrec.materialize first"
        )
    print(f"derived files verified for {derived['records']} tasks")

    with FakeEndpoint() as endpoint:
        os.environ["VLLM_BASE_URL"] = endpoint.base_url
        os.environ["VLLM_API_KEY"] = "EMPTY"
        model = args.model if args.model_swap else "fake"
        os.environ["VLLM_MODEL"] = model
        os.environ["VLLM_TIMEOUT"] = "30"
        os.environ["VLLM_MAX_RETRIES"] = "1"
        os.environ["VLLM_TOOL_MODE"] = args.tool_mode
        config = EndpointConfig(
            base_url=endpoint.base_url,
            model=model,
            timeout=30,
            max_retries=1,
        )

        print("== 1. endpoint probe (native + text fallback)")
        probe = check_endpoint(config)
        (out / "endpoint.json").write_text(
            json.dumps(probe, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if not probe["ok"] or not probe["native"]["ok"] or not probe["text"]["ok"]:
            raise SystemExit("fake endpoint probe failed; it must support both transports")
        print(
            f"native tool calls: {probe['native']['ok']}, "
            f"text fallback: {probe['text']['ok']}, "
            f"selected: {probe['selected_transport']}"
        )
        print(f"dry-run harness transport: {args.tool_mode}")

        if args.model_swap:
            code = _model_swap_dry_run(args, levels)
            print(
                f"local fake-endpoint model-swap dry run finished in {time.time() - started:.1f}s"
            )
            print(f"artifacts: {out}")
            return code

        if args.heldout:
            code = _heldout_dry_run(args, levels, config)
            print(f"local fake-endpoint held-out dry run finished in {time.time() - started:.1f}s")
            print(f"artifacts: {out}")
            return code

        print("== 2. L3 smoothing (500 train + 100 pilot)")
        smoothing_tasks = [
            task
            for split in ("train", "pilot")
            for task in load_tasks(split=split, tasks_path=levels.tasks_path, require_derived=False)
        ]
        artifact = smooth_tasks(
            smoothing_tasks,
            LLMClient(config, temperature=0.0),
            out / "smoothing",
            workers=args.smoothing_workers,
            levels=levels,
        )
        print(
            f"smoothing records: {len(artifact.records)} "
            f"(splits {artifact.splits}), fallbacks {artifact.fallbacks}"
        )

        print("== 3. detector refit on smoothed wishes (real encoder, CPU)")
        if args.skip_detector:
            detector_path = REPO_ROOT / "results" / "detector" / "model.json"
            print(f"using committed detector: {detector_path}")
        else:
            refit = train_detector(
                tasks_path=levels.tasks_path,
                smoothing_path=out / "smoothing" / "wishes.jsonl",
                output_dir=out / "detector-smoothed",
                run_id=args.run_id,
            )
            detector_path = Path(refit["output_dir"]) / "model.json"
            metrics = refit["metrics"]["detection"]["encoder"]
            print(
                "refit macro-F1 "
                f"{metrics['macro_f1']:.3f}, constraints AUROC "
                f"{metrics['per_label']['constraints']['auroc']:.3f}"
            )

        tasks = _pilot_tasks(args.tasks, levels)
        print(
            f"== 4. {len(tasks)}-task x 9-condition x {args.samples}-sample dry run "
            f"({args.shards} shards): {[task.key for task in tasks]}"
        )
        run_dir = out / "run"
        for shard in range(args.shards):
            print(f"-- shard {shard + 1}/{args.shards}")
            result = run_units(
                tasks=tasks,
                conditions=resolve_conditions(None),
                run_id=args.run_id,
                output_dir=run_dir,
                samples=args.samples,
                workers=args.workers,
                smoothing_path=out / "smoothing" / "wishes.jsonl",
                detector_path=detector_path,
                shard=shard,
                shards=args.shards,
                levels=levels,
                progress=lambda _message: None,
            )
            print(
                f"   units {result['summary']['units']}/"
                f"{result['summary']['planned_units']} "
                f"status={result['manifest']['status']}"
            )

        print("== 5. aggregate report")
        summary = build_report([run_dir], tasks_path=levels.tasks_path)
        report_path = out / "run" / "report.md"
        (out / "run" / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        report_path.write_text(render_report(summary), encoding="utf-8")
        print(render_report(summary))

    print("== 6. paired task-level bootstrap")
    bootstrap = build_bootstrap(
        run_dir / "results.jsonl",
        resamples=args.resamples,
        summary_path=run_dir / "summary.json",
    )
    (run_dir / "bootstrap.json").write_text(
        json.dumps(bootstrap, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "bootstrap.md").write_text(render_markdown(bootstrap), encoding="utf-8")
    print(f"bootstrap: {bootstrap['tasks']} tasks, {len(bootstrap['contrasts'])} contrasts")
    elapsed = time.time() - started
    print(f"local fake-endpoint dry run finished in {elapsed:.1f}s")
    print(f"artifacts: {out}")
    if not summary["complete"] or summary["heldout_tasks_used"]:
        print("ERROR: dry run is incomplete or touched held-out tasks")
        return 1
    print("OK: all planned units completed with the fake endpoint; no GPU was used")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
