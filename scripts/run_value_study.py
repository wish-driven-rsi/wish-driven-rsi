#!/usr/bin/env python3
"""Run the value/policy conditions: single-category clarification (SC_*) and learned-policy P1.

Custom conditions reuse the H3 harness (targeted prepass + Requirements block + self-check repair)
through the same loop code.  Model/endpoint/token handling is shared with run_vertex_full.py.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from wishrec.harness.conditions import Condition
    from wishrec.harness.models import Task

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_vertex_full as rvf  # noqa: E402

SC_CATS = [
    ("SC_SIG", "signature_types"),
    ("SC_EX", "examples"),
    ("SC_CON", "constraints"),
    ("SC_ERR", "error_behaviour"),
]
SC_NAMES = [name for name, _ in SC_CATS]


class _StopError(Exception):
    """Unused sentinel exception kept for API parity."""


class FixedSelector:
    """Question selector returning a fixed list of categories (for SC/P1 conditions)."""

    def __init__(self, items: list[Any]) -> None:
        self.items = list(items)

    def select_questions(self, _wish: str) -> list[Any]:
        """Return the fixed category list regardless of the wish."""
        return self.items


def main() -> int:
    """Run the SC/policy plan against Vertex; return a process exit code."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemini-3.7-flash", choices=sorted(rvf.MODELS))
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--plan", choices=["sc", "policy"], required=True)
    ap.add_argument(
        "--selections", type=Path, default=None, help="task_key -> ordered categories (policy plan)"
    )
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--workers", type=int, default=36)
    ap.add_argument("--rpm", type=int, default=240)
    ap.add_argument("--credits", type=float, default=70.0)
    ap.add_argument("--eval-conc", type=int, default=8)
    ap.add_argument("--gen-max", type=int, default=8192)
    ap.add_argument("--stake-max", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    config_dir = rvf.find_config_dir()
    if config_dir is None:
        print("No authenticated gcloud account found.", file=sys.stderr)
        return 2
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/sa_mplcache")  # noqa: S108  # fixed shared path is the intended cross-process cache
    os.environ["WISHREC_GENERATOR_MAX_TOKENS"] = str(args.gen_max)
    os.environ["WISHREC_STAKEHOLDER_MAX_TOKENS"] = str(args.stake_max)
    os.environ["WISHREC_DIRECT_MAX_TOKENS"] = "16384"
    for prefix in ("VLLM_", "VLLM_FRONTIER_"):
        os.environ[prefix + "BASE_URL"] = rvf.URL
        os.environ[prefix + "API_KEY"] = "vertex-oauth"
        os.environ[prefix + "MODEL"] = args.model
        os.environ[prefix + "TOOL_MODE"] = "native"
        os.environ[prefix + "SEND_SEED"] = "false"
        os.environ[prefix + "ENABLE_THINKING"] = "none"
        os.environ[prefix + "TEMPERATURE"] = "0.7"
        os.environ[prefix + "TOP_P"] = "0.95"
        os.environ[prefix + "TIMEOUT"] = "180"
        os.environ[prefix + "MAX_RETRIES"] = "3"

    from wishrec.detector.policy import clamp_selection, selected_questions
    from wishrec.detector.trained import CategoryScore, TrainedDetector
    from wishrec.harness import config as config_mod
    from wishrec.harness import execution as execution_mod
    from wishrec.harness import loop as loop_mod
    from wishrec.harness import stakeholder as stakeholder_mod
    from wishrec.harness.conditions import Condition
    from wishrec.harness.config import (
        atomic_write_json,
        generator_config,
        harness_source_hash,
        utc_now_iso,
    )
    from wishrec.harness.llm import LLMClient
    from wishrec.harness.models import load_tasks
    from wishrec.smoothing import load_smoothing

    config_mod.GENERATOR_MAX_TOKENS = args.gen_max
    cast("Any", config_mod).STAKEHOLDER_MAX_TOKENS = args.stake_max
    loop_mod.GENERATOR_MAX_TOKENS = args.gen_max
    cast("Any", loop_mod).DIRECT_MAX_TOKENS = 16384
    cast("Any", stakeholder_mod).STAKEHOLDER_MAX_TOKENS = args.stake_max

    _eval_sem = threading.Semaphore(max(1, args.eval_conc))
    _orig_run: Callable[..., execution_mod.RunResult] = execution_mod._run

    def _limited_run(*a: object, **kw: object) -> execution_mod.RunResult:
        with _eval_sem:
            return _orig_run(*a, **kw)

    execution_mod._run = _limited_run
    _orig_scrubbed = execution_mod.scrubbed_env

    def _scrubbed_env(workspace: Path) -> dict[str, str]:
        env = _orig_scrubbed(workspace)
        if os.environ.get("MPLCONFIGDIR"):
            env["MPLCONFIGDIR"] = os.environ["MPLCONFIGDIR"]
        return env

    execution_mod.scrubbed_env = _scrubbed_env

    price_in, price_out = rvf.MODELS[args.model]
    vertex = rvf.Vertex(config_dir, args.credits, args.model, rpm=args.rpm)
    vertex.price_in, vertex.price_out = price_in, price_out
    vertex.refresh()
    cast("Any", LLMClient)._openai = lambda _self: vertex

    # tasks and detector
    tasks = load_tasks(split="pilot", limit=args.limit)
    tasks.sort(key=lambda t: t.key)
    art = load_smoothing(ROOT / "results/runs/r2b-pilot/smoothing/wishes.jsonl")
    art.apply_to_tasks(tasks, require_all=True)
    det = TrainedDetector(
        json.loads((ROOT / "results/runs/r2b-pilot/detector-smoothed/model.json").read_text())
    )
    texts = [t.levels["L3"] for t in tasks]
    probs = det.predict_proba(texts)
    selection = clamp_selection(probs, det.threshold)
    asked_ordered = selected_questions(probs, det.threshold)
    k_by_task = {t.key: int(selection[i].sum()) for i, t in enumerate(tasks)}
    prob_by_task = {t.key: probs[i] for i, t in enumerate(tasks)}

    selections: dict[str, Any] | None = None
    if args.plan == "policy":
        if not args.selections:
            raise SystemExit("--selections is required for the policy plan")
        selections = json.loads(args.selections.read_text())
        for t in tasks:
            cats = selections.get(t.key)
            if not cats:
                raise SystemExit(f"missing selection for {t.key}")
            if len(cats) != k_by_task[t.key]:
                raise SystemExit(
                    f"{t.key}: {len(cats)} selections but fixed policy asks {k_by_task[t.key]}"
                )

    conditions = []
    if args.plan == "sc":
        conditions = [
            Condition(
                name=name,
                level="L3",
                dialogue=False,
                question_budget=0,
                description=f"single-category clarification: {cat}",
                targeted=True,
            )
            for name, cat in SC_CATS
        ]
        cat_by_cond = dict(SC_CATS)
    else:
        conditions = [
            Condition(
                name="P1",
                level="L3",
                dialogue=False,
                question_budget=0,
                description="learned value policy: top-k categories by predicted recovery",
                targeted=True,
            )
        ]
        cat_by_cond = {}

    run_dir = ROOT / "results" / "runs" / args.run_id
    (run_dir / "units").mkdir(parents=True, exist_ok=True)
    if selections is not None:
        (run_dir / "selections.json").write_text(json.dumps(selections, indent=1, sort_keys=True))
    manifest = {
        "run_id": args.run_id,
        "created_at": utc_now_iso(),
        "kind": "value-study",
        "plan": args.plan,
        "model": args.model,
        "endpoint": rvf.URL,
        "conditions": [c.name for c in conditions],
        "task_keys": [t.key for t in tasks],
        "sample_indices": list(range(args.samples)),
        "caps": {"generator": args.gen_max, "stakeholder": args.stake_max, "direct": 16384},
        "selections_sha256": hashlib.sha256(
            json.dumps(selections, sort_keys=True).encode()
        ).hexdigest()
        if selections
        else None,
        "detector": str(ROOT / "results/runs/r2b-pilot/detector-smoothed/model.json"),
        "smoothing": str(ROOT / "results/runs/r2b-pilot/smoothing/wishes.jsonl"),
        "harness_source_hash": harness_source_hash(),
        "fixed_policy_k": k_by_task,
        "fixed_policy_asked": asked_ordered,
        "detector_probabilities": {
            t.key: [round(float(x), 6) for x in probs[i]] for i, t in enumerate(tasks)
        },
        "labels": list(det.labels),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))

    def selector_for(condition: Condition, task: Task) -> FixedSelector:
        if args.plan == "sc":
            c = cat_by_cond[condition.name]
            p = float(prob_by_task[task.key][det.labels.index(c)])
            return FixedSelector([CategoryScore(category=c, score=p)])
        cats = cast("dict[str, Any]", selections)[task.key]
        return FixedSelector(
            [CategoryScore(category=c, score=1.0 - 0.01 * i) for i, c in enumerate(cats)]
        )

    def unit_file(condition: Condition, task: Task, sample_index: int) -> Path:
        safe = task.key.replace("/", "__")
        return run_dir / "units" / condition.name / str(sample_index) / f"{safe}.json"

    planned = [(c, t, s) for c in conditions for t in tasks for s in range(args.samples)]
    stop = threading.Event()
    counts = {"done": 0, "skip": 0, "err": 0, "halt": 0}
    lock = threading.Lock()
    start = time.monotonic()

    def work(condition: Condition, task: Task, sample_index: int) -> tuple[str, str | None]:
        path = unit_file(condition, task, sample_index)
        if path.exists():
            with contextlib.suppress(OSError, ValueError, AttributeError):
                old = json.loads(path.read_text())
                if old.get("status") == "complete" and not old.get("api_error"):
                    return "skip", None
        if stop.is_set():
            return "halt", None
        client = LLMClient(
            generator_config(), seed=config_mod.GENERATOR_SEED + sample_index, purpose="generator"
        )
        try:
            result = loop_mod.run_unit(
                task,
                condition,
                client,
                detector=selector_for(condition, task),
                siblings=None,
                seed=config_mod.GENERATOR_SEED + sample_index,
                run_id=args.run_id,
                sample_index=sample_index,
            )
        except rvf.Halt as exc:
            stop.set()
            return "halt", str(exc)
        except Exception as exc:  # noqa: BLE001
            result = {
                "condition": condition.name,
                "task_key": task.key,
                "sample_index": sample_index,
                "pass": False,
                "pass_at_1": False,
                "bucket": "HarnessError",
                "turns": 0,
                "questions": 0,
                "api_error": f"{type(exc).__name__}: {exc}",
                "status": "error",
                "duration_s": 0.0,
                "totals": {},
                "detector_questions": [],
                "messages": [],
                "llm_calls": [],
                "trace_events": [{"event": "harness_error", "error": str(exc)[:500]}],
            }
        result["condition"] = condition.name
        result["task_key"] = task.key
        result["run_id"] = args.run_id
        result["sample_index"] = sample_index
        if "status" not in result:
            result["status"] = "complete"
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, result)
        return ("err" if result.get("api_error") else "done"), result.get("api_error")

    n_total = len(planned)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(work, c, t, s): (c, t, s) for c, t, s in planned}
        for i, fut in enumerate(as_completed(futures), 1):
            status, _info = fut.result()
            with lock:
                counts[status] += 1
            if status == "done" and i % 20 == 0:
                print(
                    f"[{args.plan}] {i}/{n_total} processed; {counts} "
                    f"requests={vertex.requests} ~${vertex.spent_micro / 1e6:.2f}",
                    flush=True,
                )
            if status == "halt":
                stop.set()
                for f in futures:
                    f.cancel()
    # write results.jsonl of completed units
    rows = []
    for c in conditions:
        for t in tasks:
            for s in range(args.samples):
                p = unit_file(c, t, s)
                if p.exists():
                    d = json.loads(p.read_text())
                    rows.append(
                        {
                            k: d.get(k)
                            for k in (
                                "condition",
                                "task_key",
                                "sample_index",
                                "pass",
                                "pass_at_1",
                                "bucket",
                                "turns",
                                "questions",
                                "api_error",
                                "duration_s",
                                "totals",
                            )
                        }
                    )
    (run_dir / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    manifest["finished_at"] = utc_now_iso()
    manifest["counts"] = counts
    manifest["spent_usd_estimate"] = round(vertex.spent_micro / 1e6, 3)
    manifest["requests"] = vertex.requests
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(
        f"[{args.plan}] finished: {counts}, rows={len(rows)}, "
        f"~${vertex.spent_micro / 1e6:.2f}, wall={time.monotonic() - start:.0f}s",
        flush=True,
    )
    return 0 if counts["halt"] == 0 else 3


if __name__ == "__main__":
    raise SystemExit(main())
