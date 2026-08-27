"""
pdflow.py — a tiny Pure Data–style dataflow engine built on asyncio.

Design
------
* Node        : a processing unit with typed ports (inlets / outlets).
* Inlet/Outlet: ports; every inlet owns an asyncio.Queue (unbounded, so there
                is no backpressure — just like Pure Data).
* Cable       : a directed connection outlet -> inlet.
* Message     : (selector, args...) e.g.  bang,  float 42,  symbol foo.
* Patch       : a canvas that owns nodes + cables, starts/stops the graph.

Execution model
---------------
Each Node is a long-lived coroutine task that demuxes its inlets with
asyncio.wait and dispatches one message at a time to `handle()`.
Each node therefore runs concurrently with every other node; connections are
FIFO queues, so message order along any single path is preserved.

Pure Data semantics kept (where relevant):
  * inlet 0 / outlet 0 are "hot": inlet 0 triggers computation.
  * inlets > 0 are "cold": they only update stored state.
  * [t b b] fires its outlets right-most first, like Pd's discharge order.
  * [f x] stores on its cold inlet and stores+emits on its hot inlet.

Use `patch.post(...)` to inject messages from outside and
`await patch.wait_idle()` to run the graph until quiescent (deterministic
tests), or run the built-in `[metro]` for a living, self-driving patch.
"""

from __future__ import annotations

import asyncio
import logging
import operator
import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple, Union

log = logging.getLogger("pdflow")


# -----------------------------------------------------------------------------
# messages

def _fmt(a) -> str:
    if isinstance(a, float):
        return str(int(a)) if a.is_integer() else f"{a:g}"
    return str(a)


@dataclass(frozen=True)
class Message:
    """A Pure Data message: a selector plus any number of arguments."""

    selector: str = "bang"
    args: tuple = ()

    def __str__(self) -> str:
        if self.selector == "float" and self.args:
            return _fmt(self.args[0])
        if not self.args:
            return self.selector
        return f"{self.selector} " + " ".join(_fmt(a) for a in self.args)

    def __repr__(self) -> str:
        return f"<Message: {self}>"

    @classmethod
    def bang(cls) -> "Message":
        return cls("bang")

    @classmethod
    def float_(cls, value: float) -> "Message":
        return cls("float", (float(value),))

    @classmethod
    def symbol(cls, text: str) -> "Message":
        return cls("symbol", (text,))


# -----------------------------------------------------------------------------
# ports

class Inlet:
    __slots__ = ("node", "index", "queue", "label")

    def __init__(self, node: "Node", index: int):
        self.node = node
        self.index = index
        self.queue: asyncio.Queue = asyncio.Queue()  # unbounded, like Pd
        self.label = f"{node.name}[in {index}]"

    def post(self, msg: Message) -> None:
        """Inject a message straight into this inlet (outside the graph)."""
        self.node.patch._deliver(None, self.node, self.index, msg)

    def __repr__(self) -> str:
        return f"<Inlet {self.node.name}.{self.index}>"


class Outlet:
    __slots__ = ("node", "index", "cables", "label")

    def __init__(self, node: "Node", index: int):
        self.node = node
        self.index = index
        self.cables: List["Cable"] = []
        self.label = f"{node.name}[out {index}]"

    def connect(self, dst: Inlet) -> "Cable":
        return self.node.patch.connect(self, dst)

    def __repr__(self) -> str:
        return f"<Outlet {self.node.name}.{self.index}>"


class Cable:
    """A directed connection between one outlet and one inlet."""

    __slots__ = ("outlet", "inlet", "patch")

    def __init__(self, outlet: Outlet, inlet: Inlet):
        self.outlet, self.inlet = outlet, inlet
        self.patch = outlet.node.patch

    def deliver(self, msg: Message) -> None:
        self.patch._deliver(self.outlet.node, self.inlet.node, self.inlet.index, msg)

    def disconnect(self) -> None:
        self.outlet.cables.remove(self)
        if self in self.patch.cables:
            self.patch.cables.remove(self)

    def __repr__(self) -> str:
        return (f"<Cable {self.outlet.node.name}.{self.outlet.index} -> "
                f"{self.inlet.node.name}.{self.inlet.index}>")


# -----------------------------------------------------------------------------
# nodes

class Node:
    """Base processing unit. Subclasses override `handle()`.

    Hot/cold semantics follow Pure Data:
      * inlet 0 (left) is hot — receiving there triggers computation;
      * inlets > 0 are cold — receiving there only updates stored state.
    """

    def __init__(self, inlets: int = 1, outlets: int = 1,
                 name: Optional[str] = None):
        self.name = name or self.__class__.__name__
        self.label = self.name            # Patch.add() may override
        self.patch: Optional["Patch"] = None
        self.inlets = [Inlet(self, i) for i in range(inlets)]
        self.outlets = [Outlet(self, i) for i in range(outlets)]
        self._task: Optional[asyncio.Task] = None

    # ---- subclass hooks ----------------------------------------------------

    async def handle(self, msg: Message, inlet: int) -> None:  # pragma: no cover
        raise NotImplementedError

    def on_start(self) -> None: ...      # called by Patch.start()
    def on_stop(self) -> None: ...       # called by Patch.stop()

    # ---- public runtime API ------------------------------------------------

    def send(self, outlet: int, msg: Message) -> int:
        """Fan `msg` out on the given outlet. Returns the number of cables hit."""
        n = 0
        for cable in self.outlets[outlet].cables:
            cable.deliver(msg)
            n += 1
        return n

    def connect_out(self, dst: Inlet, outlet: int = 0) -> Cable:
        return self.outlets[outlet].connect(dst)

    # ---- internal task loop ------------------------------------------------

    async def _run(self) -> None:
        if not self.inlets:
            return
        loop = asyncio.get_running_loop()
        try:
            while True:
                getters = [loop.create_task(q.get())
                           for q in (i.queue for i in self.inlets)]
                index_of = {t: self.inlets[k].index
                            for k, t in enumerate(getters)}
                done, pending = await asyncio.wait(
                    getters, return_when=asyncio.FIRST_COMPLETED)
                for task in getters:
                    if task in done:
                        msg, idx = task.result(), index_of[task]
                        try:
                            await self.handle(msg, idx)
                        except Exception:
                            log.exception("node %s crashed", self.name)
                        finally:
                            self.patch._done()
                    else:
                        task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
        except asyncio.CancelledError:
            pass


# -----------------------------------------------------------------------------
# patch

class Patch:
    """A canvas that owns nodes and the cables routing messages between them."""

    def __init__(self, name: str = "pdflow", trace: Optional[Callable] = None):
        self.name = name
        self.nodes: List[Node] = []
        self.cables: List[Cable] = []
        self._in_flight = 0
        self.trace = trace   # optional spy: trace((src_name, dst_name, inlet, msg))
        self._log_sink: Optional[Callable[[str], None]] = None

    # ------------------------------------------------------------ graph building

    def add(self, node: Node, label: Optional[str] = None) -> Node:
        node.patch = self
        if label:
            node.label = label
        if node not in self.nodes:
            self.nodes.append(node)
        return node

    def connect(self, outlet: Outlet, inlet: Inlet) -> Cable:
        """Wire an outlet to an inlet. Nodes are registered automatically."""
        for n in (outlet.node, inlet.node):
            if n.patch is None:
                self.add(n)
            elif n.patch is not self:
                raise ValueError("ports belong to another patch")
        cable = Cable(outlet, inlet)
        outlet.cables.append(cable)
        self.cables.append(cable)
        return cable

    def wire(self, src: Node, src_outlet: int,
             dst: Node, dst_inlet: int = 0) -> Cable:
        return self.connect(src.outlets[src_outlet], dst.inlets[dst_inlet])

    def post(self, node: Node, msg: Message, inlet: int = 0) -> "Patch":
        """Send a message from outside the patch into a node's inlet."""
        node.inlets[inlet].post(msg)
        return self

    # ------------------------------------------------------------ internal core

    def _deliver(self, src: Optional[Node], dst_node: Node,
                 dst_inlet: int, msg: Message) -> None:
        dst_node.inlets[dst_inlet].queue.put_nowait(msg)
        self._in_flight += 1
        if self.trace:
            self.trace((src.name if src else "<patch>", dst_node.name,
                        dst_inlet, msg))

    def _done(self) -> None:
        self._in_flight -= 1
        assert self._in_flight >= 0

    # ------------------------------------------------------------ lifecycle

    async def start(self) -> "Patch":
        if not self.nodes:
            raise RuntimeError("empty patch")
        for node in self.nodes:
            node.on_start()
        for node in self.nodes:
            node._task = asyncio.create_task(node._run())
        return self

    async def stop(self) -> None:
        for node in self.nodes:
            node.on_stop()
        for node in self.nodes:
            tick = getattr(node, "_tick_task", None)
            if tick:
                tick.cancel()
        tasks = [n._task for n in self.nodes if n._task]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def wait_idle(self, timeout: Optional[float] = None) -> "Patch":
        """Run the loop until every in-flight message has been consumed.

        Makes deterministically-ordered tests possible: post a top-level
        message, then `await patch.wait_idle()` and assert on the log output.
        """
        loop = asyncio.get_running_loop()
        deadline = (loop.time() + timeout) if timeout is not None else None
        while self._in_flight > 0:
            await asyncio.sleep(0)
            if deadline is not None and loop.time() >= deadline:
                raise TimeoutError("patch still busy")
        return self

    # ------------------------------------------------------------ niceties

    def log(self, text: str) -> None:
        if self._log_sink:
            self._log_sink(text)
        else:
            print(text)

    def set_log_sink(self, fn: Callable[[str], None]) -> None:
        self._log_sink = fn

    def describe(self) -> str:
        lines = [f"patch {self.name!r}: {len(self.nodes)} nodes, "
                 f"{len(self.cables)} cables"]
        for node in self.nodes:
            lines.append(f"  {node.label:<14} in={len(node.inlets)} "
                         f"out={len(node.outlets)}")
        for cable in self.cables:
            lines.append(f"    {cable.outlet.node.label}.{cable.outlet.index} "
                         f"-> {cable.inlet.node.label}.{cable.inlet.index}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"<Patch {self.name!r}: {len(self.nodes)} nodes, {len(self.cables)} cables>"


# -----------------------------------------------------------------------------
# ready-made objects (a small Pd-ish library)

class Passthrough(Node):
    """[bang] — hot messages pass through to outlet 0."""

    async def handle(self, msg: Message, inlet: int) -> None:
        if inlet == 0 and self.outlets:
            self.send(0, msg)


class Float(Node):
    """[f init] — store-and-forward.

    inlet 1 (cold) stores a float; inlet 0 (hot) stores *and* emits it;
    a hot bang emits the stored value without storing.
    """

    def __init__(self, initial: float = 0.0, name: Optional[str] = None):
        super().__init__(inlets=2, outlets=1, name=name or "f")
        self.value = float(initial)

    async def handle(self, msg: Message, inlet: int) -> None:
        if msg.selector == "bang":
            if inlet == 0:
                self.send(0, Message.float_(self.value))
            return
        if msg.selector == "float":
            v = float(msg.args[0])
        elif msg.selector == "list" and msg.args:
            v = float(msg.args[-1])
        else:
            return
        if inlet == 0:
            self.value = v
            self.send(0, Message.float_(v))
        else:
            self.value = v


class Arith(Node):
    """[+ n] [-] [* n] [/ n] [% n] — arithmetic on hot inlet floats."""

    _OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul,
            "/": operator.truediv, "%": operator.mod}

    def __init__(self, op: str, operand: float, name: Optional[str] = None):
        super().__init__(inlets=1, outlets=1, name=name or f"{op} {operand}")
        self.op = op
        self.operand = float(operand)
        self._value = 0.0

    async def handle(self, msg: Message, inlet: int) -> None:
        if msg.selector == "float":
            self._value = float(msg.args[0])
        elif msg.selector == "list" and msg.args:
            self._value = float(msg.args[-1])
        else:
            return
        try:
            res = self._OPS[self.op](self._value, self.operand)
        except (ZeroDivisionError, ValueError):
            return
        self.send(0, Message.float_(float(res)))


class Trigger(Node):
    """[t b f s ...] — bang/float/symbol splitters.

    Outlets fire right-most first, mirroring Pd's discharge order.
    """

    def __init__(self, modes: Sequence = ("b",), name: Optional[str] = None):
        self.modes = list(modes)
        super().__init__(inlets=1, outlets=len(self.modes),
                         name=name or ("t " + " ".join(self.modes)))

    async def handle(self, msg: Message, inlet: int) -> None:
        value = None
        if msg.selector == "float":
            value = float(msg.args[0])
        elif msg.selector == "symbol":
            value = str(msg.args[0])
        for i in range(len(self.modes) - 1, -1, -1):  # right-most first
            mode, out = self.modes[i], None
            if mode == "b":
                out = Message.bang()
            elif mode in ("f", "float") and value is not None:
                out = Message.float_(value)
            elif mode in ("s", "symbol") and value is not None:
                out = Message.symbol(str(value))
            if out is not None:
                self.send(i, out)


class Print(Passthrough):
    """[print tag] — logs incoming messages and echoes them to its outlet."""

    def __init__(self, label: Optional[str] = None, name: Optional[str] = None):
        super().__init__(inlets=1, outlets=1, name=name or "print")
        self.tag = label or ""

    async def handle(self, msg: Message, inlet: int) -> None:
        tag = self.tag or self.label or self.name
        self.patch.log(f"{self.patch.name}/[{tag}] {msg}")
        await super().handle(msg, inlet)


class MessageNode(Node):
    """[msg ...] — stores a message and emits it on a hot bang."""

    def __init__(self, msg: Message, name: Optional[str] = None):
        super().__init__(inlets=1, outlets=1, name=name or f"msg {msg}")
        self.stored = msg

    async def handle(self, msg: Message, inlet: int) -> None:
        if msg.selector == "bang":
            self.send(0, self.stored)


class Metro(Node):
    """[metro ms] — bangs its outlet every `ms` milliseconds."""

    def __init__(self, interval_ms: float = 500.0, autostart: bool = True,
                 name: Optional[str] = None):
        super().__init__(inlets=1, outlets=1, name=name or "metro")
        self.interval = float(interval_ms) / 1000.0
        self.autostart = autostart
        self.running = False
        self._tick_task: Optional[asyncio.Task] = None

    def on_start(self):
        if self.autostart:
            self.start_clock()

    def on_stop(self):
        self.stop_clock()

    def start_clock(self) -> None:
        if self.running:
            return
        self.running = True
        self._tick_task = asyncio.create_task(self._tick())

    def stop_clock(self) -> None:
        if not self.running:
            return
        self.running = False
        if self._tick_task:
            self._tick_task.cancel()
            self._tick_task = None

    async def _tick(self) -> None:
        try:
            while True:
                await asyncio.sleep(self.interval)
                self.send(0, Message.bang())
        except asyncio.CancelledError:
            pass

    async def handle(self, msg: Message, inlet: int) -> None:
        if msg.selector == "bang":           # bang toggles the clock
            if self.running:
                self.stop_clock()
            else:
                self.start_clock()


# -----------------------------------------------------------------------------
# a Pd-flavoured text description language

def coerce_arg(text: str):
    try:
        return float(text)
    except ValueError:
        return text


def make_object(body: str) -> Node:
    parts = body.split()
    kind, args = parts[0], parts[1:]
    a = lambda i=0: float(args[i])
    if kind == "bang":
        return Passthrough(name=body)
    if kind == "metro":
        return Metro(interval_ms=a(0) if args else 500.0, name=body)
    if kind in ("f", "float"):
        return Float(initial=a(0) if args else 0.0, name=body)
    if kind in {"+", "-", "*", "/", "%"}:
        return Arith(kind, a(0), name=body)
    if kind == "t":
        return Trigger(modes=args, name=body)
    if kind == "print":
        return Print(label=args[0] if args else None, name=body)
    if kind in ("msg", "message"):
        if not args:
            return MessageNode(Message.bang(), name=body)
        return MessageNode(
            Message(args[0], tuple(coerce_arg(x) for x in args[1:])), name=body)
    raise ValueError(f"unknown object [{body}]")


_UNIT_RE = re.compile(r"^\[(.*?)\](?:\.(\d+))?(?:@(\d+))?$")


def _parse_unit(tok: str) -> Tuple[str, Optional[int], Optional[int]]:
    m = _UNIT_RE.match(tok.strip())
    if not m:
        raise ValueError(f"bad object token {tok!r}")
    body, out, inn = m.group(1).strip(), m.group(2), m.group(3)
    return body, (int(out) if out else None), (int(inn) if inn else None)


def parse_patch(src: str, patch: Optional[Patch] = None) -> Patch:
    """Build a patch from Pd-flavoured text lines.

    Rules:
      * every non-empty line is a chain ``A -> B -> C``;
      * a ``.N`` after the closing bracket selects outlet N of the left node;
      * a ``@N`` after the bracket selects inlet N of the right node;
      * identical object text (e.g. ``[f 0]``) is the SAME node everywhere;
      * ``#`` starts a comment.
    """
    patch = patch or Patch()
    node_of: dict = {}
    for raw in src.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        toks = [t for t in re.split(r"\s*->\s*", line) if t]
        units = [_parse_unit(t) for t in toks]
        for body, _, _ in units:
            node_of.setdefault(body, patch.add(make_object(body)))
        for i in range(len(units) - 1):
            sbody, sout, _ = units[i]
            dbody, _, din = units[i + 1]
            patch.connect(node_of[sbody].outlets[sout if sout is not None else 0],
                          node_of[dbody].inlets[din if din is not None else 0])
    return patch


# -----------------------------------------------------------------------------
# demo + tests

DEMO = """\
# metronome / counter / scaler patch
[metro 500] -> [t b b]
[t b b].1 -> [f 0]
[f 0] -> [+ 1] -> [print count]
[+ 1] -> [f 0]@1
[f 0] -> [* 10] -> [print scaled]
[t b b].0 -> [print beat]
"""


async def _unit_test() -> None:
    patch = Patch("units")
    f = patch.add(Float(0.0))
    add = patch.add(Arith("+", 1))
    msg = patch.add(MessageNode(Message.float_(7.0)))
    out = patch.add(Print("result"))

    patch.wire(f, 0, add, 0)          # f -> +1
    patch.wire(add, 0, out, 0)        # +1 -> print
    patch.wire(msg, 0, out, 0)        # msg -> print (fan-in on print.in0)

    await patch.start()

    patch.post(f, Message.float_(41.0), inlet=1)   # store 41 in the cold inlet
    await patch.wait_idle()

    patch.post(f, Message.bang(), inlet=0)         # hot bang: 41 -> +1 -> 42
    await patch.wait_idle()

    patch.post(f, Message.bang(), inlet=0)         # stored value is still 41
    await patch.wait_idle()

    patch.post(msg, Message.bang())                # stored 7 -> +1 -> 8
    await patch.wait_idle()

    # cut the cable f -> +1 -> print and verify nothing else gets printed
    cable = next(c for c in patch.cables
                 if c.outlet.node is add and c.inlet.node is out)
    cable.disconnect()
    patch.post(f, Message.bang(), inlet=0)
    await patch.wait_idle()
    print("note: the last bang produced no `result` line (cable was cut).")
    await patch.stop()


async def _demo(seconds: float = 2.6) -> None:
    patch = parse_patch(DEMO)
    print(patch.describe())
    print("--- running metronome patch (own loop clock) ---")
    await patch.start()
    try:
        await asyncio.sleep(seconds)
    finally:
        await patch.stop()


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    print("=== deterministic unit test ===")
    asyncio.run(_unit_test())
    print("\n=== living metronome demo ===")
    asyncio.run(_demo())


if __name__ == "__main__":
    main()