"""python -m devcrew "<task>" [--max-rounds 3] [--auto-approve] [--provider local]"""
import argparse
import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

from .graph import build_graph
from .llm import ROLE_TIER, make_llm, model_name


def show(event):
    node = event.get("node", "?")
    rest = {k: v for k, v in event.items() if k != "node" and v not in (None, "", [])}
    print(f"  {node:<11} {json.dumps(rest, ensure_ascii=False)[:300]}", flush=True)


def ask_human(info):
    print("\n=== HUMAN APPROVAL GATE ===")
    print(f"files: {', '.join(info['files'])}\ntests passed: {info['test_passed']}  fix rounds: {info['rounds']}")
    if info.get("review"):
        print(f"review: {info['review']['verdict']} {info['review']['issues'] or ''}")
    print(f"static checks: {info.get('checks') or 'clean'}")
    while True:
        action = input("approve / revise / reject? ").strip().lower()
        if action in ("approve", "revise", "reject"):
            return {"action": action, "feedback": input("what should change? ") if action == "revise" else ""}


def main():
    load_dotenv()
    ap = argparse.ArgumentParser(description="DevCrew: planner, coder, tester and reviewer agents orchestrated by LangGraph")
    ap.add_argument("task")
    ap.add_argument("--provider", default=os.getenv("LLM_PROVIDER", "local"))
    ap.add_argument("--max-rounds", type=int, default=3, help="max coder fix rounds before a human decides")
    ap.add_argument("--auto-approve", action="store_true", help="approve at the human gate without asking")
    ap.add_argument("--output-dir", default="output")
    a = ap.parse_args()

    run_dir = Path(a.output_dir) / datetime.now().strftime("%Y%m%d-%H%M%S")
    graph = build_graph(lambda role: make_llm(role, a.provider), publish_dir=Path(a.output_dir) / "published")
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 60,
              "run_name": "devcrew", "tags": ["homework4"], "metadata": {"task": a.task}}
    print("models: " + ", ".join(f"{r}={model_name(r, a.provider)}" for r in ROLE_TIER))
    if os.getenv("LANGSMITH_TRACING") == "true":
        print("LangSmith tracing is on (project: %s)" % os.getenv("LANGSMITH_PROJECT", "default"))

    payload = {"task": a.task, "max_rounds": a.max_rounds, "workspace": str(run_dir / "workspace"), "history": []}
    seen = 0
    try:
        while True:
            for _ in graph.stream(payload, config, stream_mode="updates"):
                history = graph.get_state(config).values.get("history", [])
                for event in history[seen:]:
                    show(event)
                seen = len(history)
            state = graph.get_state(config)
            if not state.interrupts:
                break
            info = state.interrupts[0].value
            payload = Command(resume={"action": "approve"} if a.auto_approve else ask_human(info))
    except Exception as e:  # LLM/network errors end the run with a result instead of a traceback
        print(f"\nRun failed: {type(e).__name__}: {e}", file=sys.stderr)
        state, failed = graph.get_state(config), True
    else:
        failed = False

    values = state.values
    status = "failed" if failed else {"approved": "published", "rejected": "rejected"}.get(values.get("approval"), "stopped")
    result = {"task": a.task, "status": status, "test_passed": values.get("test_passed"), "rounds": values.get("rounds", 0),
              "review": values.get("review"), "published_path": values.get("published_path"), "history": values.get("history", [])}
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nstatus: {status}  tests passed: {result['test_passed']}  rounds: {result['rounds']}")
    print(f"published: {result['published_path']}\ntrace: {run_dir / 'result.json'}")
    sys.exit(0 if status == "published" else 1)
