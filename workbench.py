"""workbench.py — interactive CLI to build and drive a graph.

Creates nodes (via the LLM agent or verbatim), connects them, feeds inputs,
and runs the whole graph. The CLI directly manipulates whichever engine is
active — `dag.DAG` or `pdflow.Patch` — with no abstraction layer in between.

Commands
--------
    engine <dag|pdflow>   select the engine (default: pdflow)
    create <description>  generate ONE node via the agent and install it
    node <name> <code>    install a node verbatim (code text after the name)
    connect <src> <dst>   wire two nodes (dag: add_edge / pdflow: wire)
    send <node> <value>   drive an input into a node
    run [node]            dag: evaluate and print; pdflow: flush and print
    list                  show the graph
    help                  show this help
    quit / exit           leave the workbench

Node addresses accept an optional port suffix, matching the pdflow parser:
    name    -> outlet 0 / inlet 0
    name.N  -> outlet N
    name@N  -> inlet N

Driving one node without connecting it:
    dag:   `send g 21` sets params["value"]; `run g` evaluates it.
    pdflow:`send m 7` posts a float to m.inlet 0; `run` flushes printed output.

Security note: `create`/`node` execute the generated code so it can actually be
installed and driven. Only use code you trust.
"""

from __future__ import annotations

import asyncio
import re
import sys

import dag
import pdflow

HELP = __doc__

_PORT_RE = re.compile(r"^(.*?)(?:\.(\d+))?(?:@(\d+))?$")


def _parse_port(tok: str) -> tuple[str, int, int]:
    """Split a node address into (name, outlet, inlet)."""
    m = _PORT_RE.match(tok.strip())
    if not m:
        raise ValueError(f"bad node reference {tok!r}")
    name, out, inn = m.group(1), m.group(2), m.group(3)
    return name, (int(out) if out else 0), (int(inn) if inn else 0)


def _coerce_value(text: str):
    try:
        return float(text)
    except ValueError:
        return text


def _coerce_message(args: list[str]) -> pdflow.Message:
    """Turn CLI arguments into a pdflow.Message."""
    if not args:
        return pdflow.Message.bang()
    if len(args) == 1:
        v = args[0]
        try:
            return pdflow.Message.float_(float(v))
        except ValueError:
            if v == "bang":
                return pdflow.Message.bang()
            return pdflow.Message.symbol(v)
    vals = [_coerce_value(a) for a in args]
    return pdflow.Message("list", tuple(vals))


# --------------------------------------------------------------------------- #
# extracting installed nodes from generated code (a minimal exec helper)
# --------------------------------------------------------------------------- #

def _extract_func(code: str):
    """Execute node code and return the single callable function it defines."""
    ns: dict = {}
    exec(code, ns)  # noqa: S102 — required to install the generated node
    for v in ns.values():
        if callable(v) and getattr(v, "__name__", "").startswith("_") is False:
            return v
    raise ValueError("could not find a function in the node code")


def _extract_class(code: str) -> type:
    """Execute node code and return the single pdflow.Node subclass it defines."""
    ns: dict = {"Node": pdflow.Node, "Message": pdflow.Message}
    exec(code, ns)  # noqa: S102 — required to install the generated node
    for v in ns.values():
        if isinstance(v, type) and issubclass(v, pdflow.Node) and v is not pdflow.Node:
            return v
    raise ValueError("could not find a pdflow.Node subclass in the node code")


# --------------------------------------------------------------------------- #
# workbench
# --------------------------------------------------------------------------- #

class Workbench:
    """A live graph the user builds and drives through the CLI."""

    def __init__(self, engine: str = "pdflow"):
        self.engine = engine
        self.dag: dag.DAG | None = None
        self.patch: pdflow.Patch | None = None
        self._log: list[str] = []
        self._started = False
        self._meta: dict[str, str] = {}   # name -> description
        self._new_engine(engine)

    # ---- engine lifecycle ------------------------------------------------- #

    def _new_engine(self, engine: str) -> None:
        self.engine = engine
        self._meta = {}
        self._log = []
        self._started = False
        if engine == "dag":
            self.dag = dag.DAG()
            self.patch = None
        elif engine == "pdflow":
            self.patch = pdflow.Patch("workbench")
            self._p().set_log_sink(self._log.append)
            self.dag = None
        else:
            raise ValueError(f"unknown engine {engine!r} (expected dag|pdflow)")

    # ---- typed accessors (one of the two is non-None per engine) ----------- #

    def _d(self) -> dag.DAG:
        assert self.engine == "dag" and self.dag is not None
        return self.dag

    def _p(self) -> pdflow.Patch:
        assert self.engine == "pdflow" and self.patch is not None
        return self.patch

    async def _ensure_started(self) -> None:
        if self.engine == "pdflow" and not self._started:
            await self._p().start()
            self._started = True

    # ---- node creation ---------------------------------------------------- #

    async def install_generated(self, node_name: str, code: str,
                                description: str = "") -> None:
        """Install node code produced by the agent (already validated)."""
        self._meta[node_name] = description
        if self.engine == "dag":
            fn = _extract_func(code)
            self._d().add_node(node_name, func=fn)
        else:
            cls = _extract_class(code)
            # Register the node; the patch is started only when the user
            # drives it (send/run) so the whole graph is up first.
            self._p().add(cls(), label=node_name)

    # ---- graph construction ----------------------------------------------- #

    async def connect(self, src: str, dst: str) -> None:
        sname, sout, _ = _parse_port(src)
        dname, _, din = _parse_port(dst)
        if self.engine == "dag":
            self._d().add_edge(sname, dname)
        else:
            self._p().wire(self.patch_name(sname), sout,
                           self.patch_name(dname), din)

    def patch_name(self, name: str) -> pdflow.Node:
        """Look up a live pdflow node by its label."""
        for n in self._p().nodes:
            if n.label == name:
                return n
        raise KeyError(f"unknown node {name}")

    # ---- driving ---------------------------------------------------------- #

    async def send(self, node: str, *args: str) -> None:
        name, _, inn = _parse_port(node)
        if self.engine == "dag":
            value = _coerce_value(args[0]) if args else None
            self._d().set_params(name, value=value)
        else:
            await self._ensure_started()
            self._p().post(self.patch_name(name), _coerce_message(list(args)),
                            inlet=inn)

    async def run(self, node: str | None = None) -> None:
        if self.engine == "dag":
            if node:
                name, _, _ = _parse_port(node)
                print(f"{name} = {self._d().evaluate(name)!r}")
            else:
                for k, v in self._d().evaluate_all().items():
                    print(f"{k} = {v!r}")
        else:
            await self._ensure_started()
            await self._p().wait_idle()
            for line in self._log:
                print(line)
            self._log.clear()
            if not self._p().nodes:
                print("(empty patch)")

    # ---- introspection ---------------------------------------------------- #

    def list(self) -> None:
        if self.engine == "dag":
            lines = [f"engine dag — {len(self._d().nodes)} nodes"]
            for name, n in self._d().nodes.items():
                deps = sorted(n.parents)
                lines.append(f"  {name:<12}{n.func.__name__ if n.func else 'bag':<12}"
                             f"parents={deps or '-'}")
            print("\n".join(lines))
        else:
            print(f"engine pdflow — {len(self._p().nodes)} nodes, "
                  f"{len(self._p().cables)} cables")
            for cable in self._p().cables:
                print(f"  {cable.outlet.node.label}.{cable.outlet.index} "
                      f"-> {cable.inlet.node.label}.{cable.inlet.index}")

    async def stop(self) -> None:
        if self.engine == "pdflow" and self.patch:
            await self._p().stop()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _is_llm_ready() -> bool:
    import os
    return bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_BASE_URL"))


async def _create(wb: Workbench, args: list[str], model: str | None) -> None:
    desc = " ".join(args)
    if not desc:
        print("usage: create <description>")
        return
    if not _is_llm_ready():
        print("error: no OpenAI-compatible provider set. "
              "See README (OPENAI_API_KEY / OPENAI_BASE_URL).")
        return
    from agent.agent import generate_node, render
    try:
        node = generate_node(desc, wb.engine, model)
    except RuntimeError as exc:
        print(f"error: {exc}")
        return
    await wb.install_generated(node.node_name, node.code,
                               f"{desc} — {node.description}")
    print(f"[create] {node.node_name} — {node.description}")
    print(render(node, wb.engine))


async def _cmd(wb: Workbench, line: str, model: str | None) -> bool:
    """Handle one command line. Returns False to quit."""
    line = line.strip().lstrip("\ufeff").strip()
    if not line:
        return True
    parts = line.split()
    cmd, rest = parts[0].lower(), parts[1:]
    if cmd in {"quit", "exit", ":q", ":quit"}:
        return False
    if cmd == "help" or cmd == "?":
        print(HELP)
    elif cmd == "engine":
        if rest and rest[0] in ("dag", "pdflow"):
            wb._new_engine(rest[0])
            print(f"[engine] switched to {rest[0]}")
        else:
            print("usage: engine <dag|pdflow>")
    elif cmd in {"create", "add"}:
        await _create(wb, rest, model)
    elif cmd == "node":
        if not rest:
            print("usage: node <name> [code ...]  — or `node <name>` to paste a code block "
                  "(terminate with 'end')")
            return True
        name = rest[0]
        code = " ".join(rest[1:])
        if not code:
            print(f">> paste code for `{name}`, then type 'end' on its own line")
            lines: list[str] = []
            while True:
                line_in = sys.stdin.readline()
                if not line_in:
                    break
                line_in = line_in.rstrip("\n")
                if line_in.strip() in ("end", "END", "."):
                    break
                lines.append(line_in)
            code = "\n".join(lines)
        try:
            await wb.install_generated(name, code, "(verbatim)")
            print(f"[node] installed {name}")
        except Exception as exc:
            print(f"error: {exc}")
    elif cmd == "connect":
        if len(rest) < 2:
            print("usage: connect <src> <dst>")
            return True
        try:
            await wb.connect(rest[0], rest[1])
            print(f"[connect] {rest[0]} -> {rest[1]}")
        except Exception as exc:
            print(f"error: {exc}")
    elif cmd == "send":
        if not rest:
            print("usage: send <node> [value ...]")
            return True
        try:
            await wb.send(rest[0], *rest[1:])
        except Exception as exc:
            print(f"error: {exc}")
    elif cmd == "run":
        try:
            await wb.run(rest[0] if rest else None)
        except Exception as exc:
            print(f"error: {exc}")
    elif cmd in {"list", "ls"}:
        wb.list()
    elif cmd == "clear":
        print("(use 'engine' to start a fresh graph)")
    else:
        print(f"unknown command {cmd!r} — type 'help'")
    return True


async def run_cli(engine: str, model: str | None = None) -> None:
    wb = Workbench(engine)
    print(f"workbench (engine={engine}, model={model or 'auto'})")
    print("type 'help' for commands, 'quit' to exit")
    try:
        while True:
            try:
                line = input("\nwb> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not await _cmd(wb, line, model):
                break
    finally:
        await wb.stop()


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="workbench",
                                description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", choices=("dag", "pdflow"), default="pdflow",
                   help="starting engine (default: pdflow)")
    p.add_argument("--model", default=None,
                   help="override the OpenAI-compatible model")
    p.add_argument("command", nargs="*", help="optional one-shot command")
    args = p.parse_args(argv)

    if args.command:
        line = " ".join(args.command)

        async def _one() -> None:
            wb = Workbench(args.engine)
            try:
                await _cmd(wb, line, args.model)
            finally:
                await wb.stop()

        asyncio.run(_one())
        return 0

    asyncio.run(run_cli(args.engine, args.model))
    return 0


if __name__ == "__main__":
    sys.exit(main())
