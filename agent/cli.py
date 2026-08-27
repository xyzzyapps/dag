"""Simple CLI for the node-generating agent.

Usage
-----
    python -m agent.cli --engine dag "a gain node that outputs x*2"
    python -m agent.cli --engine pdflow "a metro banging every 100ms"
    python -m agent.cli --engine dag --interactive      # REPL loop
    python -m agent.cli --engine pdflow --model gpt-4o  # override model

The generated code is printed (never executed). Set OPENAI_API_KEY or
ANTHROPIC_API_KEY in the environment to pick the provider.
"""

from __future__ import annotations

import argparse
import sys

from .agent import generate_node, render, validate_code
from .context import engine_context


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="agent.cli",
        description="Generate the code for a single node in dag.py or pdflow.py.",
    )
    p.add_argument(
        "--engine",
        choices=("dag", "pdflow"),
        required=True,
        help="Which engine to target: dag.py or pdflow.py.",
    )
    p.add_argument(
        "--model",
        default=None,
        help="Override the model name (default: AGENT_MODEL, else provider default).",
    )
    p.add_argument(
        "--interactive",
        action="store_true",
        help="Run a REPL loop instead of a one-shot query.",
    )
    p.add_argument(
        "request",
        nargs="*",
        help="Natural-language description of the single node to generate.",
    )
    return p.parse_args(argv)


def _run_one(engine: str, request: str, model: str | None) -> int:
    try:
        node = generate_node(request, engine, model)
    except RuntimeError as exc:  # missing credentials
        print(f"error: {exc}", file=sys.stderr)
        return 2

    errors = validate_code(node.code)
    if errors:
        print("warning: generated code failed to parse:", file=sys.stderr)
        for e in errors:
            print(f"  {e}", file=sys.stderr)

    print(render(node, engine))
    return 0


def _repl(engine: str, model: str | None) -> int:
    print(f"<agent engine={engine} model={model or 'auto'}>")
    print("Describe a single node; blank line exits; 'q' quits.")
    while True:
        try:
            request = input("\nnode> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not request or request.lower() in {"q", "quit", "exit"}:
            return 0
        _run_one(engine, request, model)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    engine_context(args.engine)  # guard against bad engine up front
    request = " ".join(args.request).strip()
    if args.interactive or not request:
        return _repl(args.engine, args.model)
    return _run_one(args.engine, request, args.model)


if __name__ == "__main__":
    sys.exit(main())
