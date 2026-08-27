"""Engine grounding for the node agent.

Each entry gives the agent a distilled reference for one of the two engines so
the generated code matches the real API (rather than invented syntax). The
strings are deliberately compact: enough to pin down signatures and idioms, not
to reproduce the whole module.
"""

from __future__ import annotations

DAG_CONTEXT = """\
You are generating code for `dag.py`, a small DAG evaluation engine.

The engine API you are targeting:

  d = dag.DAG()
  d.add_node(name, func=None, params=None)
      - name:    str, unique node id.
      - func:    callable(parents: dict[str, object], params: dict) -> object
                 Computes the node's value from its parent results and its own
                 params. `parents` is keyed by the *source node's name*; it is
                 empty for a node with no parents.
      - params:  dict of the node's own parameters (the passed-in dict).

  d.add_edge(parent, child)      # declare `child` depends on `parent`
  d.set_params(name, **params)   # update params after creation
  d.evaluate(name)               # lazily compute `name` (topological order)
  d.dirty(name)                  # True if the node's cached value is stale
  d.invalidate(name)             # mark `name` + descendants dirty

A valid generated func looks like this (a node named "gain" that doubles the
`x` param):

  def gain_node(parents, params):
      return params["x"] * 2

  d.add_node("gain", func=gain_node, params={"x": 1})

Rules for the node you generate:
  * Emit exactly ONE func. Give it a clear snake_case name.
  * `params` is the full params dict passed to add_node; read required entries
    with .get() defaults for robustness.
  * `parents` maps parent node NAME -> its computed value. Read it as
    parents["parent_name"]; guard with .get() when the input is optional.
  * Do NOT call add_node/add_edge inside the func — that is done by the caller.
  * Keep it side-effect free; the engine handles caching and invalidation.

Driving convention (the workbench CLI):
  * `send <node> <value>` sets params["value"] on that node.
  * `run <node>` evaluates it and prints the result.
  So a standalone transform should read the driving value from
  params.get("value") — e.g.  return params.get("value", 0) * 2.
  When a node is chained, read the upstream value from parents["name"].
"""

PDFLOW_CONTEXT = """\
You are generating code for `pdflow.py`, a tiny Pure Data-style dataflow
engine built on asyncio. Nodes are long-lived coroutines; a node subclasses
`Node` and implements `handle`.

The engine API you are targeting:

  from pdflow import Node, Message

  class MyNode(Node):
      # Optional: configure port counts.
      # Node(inlets=1, outlets=1)
      async def handle(self, msg, inlet):
          # msg:   a Message with .selector ("bang"|"float"|"symbol"|"list")
          #        and .args (tuple).
          # inlet: int index of the inlet that received the message.
          # Use self.send(outlet_index, msg) to emit on an outlet.
          ...

  Built-in helpers:
      Message.bang()          -> Message("bang")
      Message.float_(v)       -> Message("float", (v,))
      Message.symbol(s)       -> Message("symbol", (s,))
  Built-in objects you may reuse or model after:
      Passthrough([bang]), Float(initial) [f], Arith(op, operand) [+, -, *, /, %],
      Trigger(modes) [t b f s], Print(tag) [print], MessageNode(msg) [msg],
      Metro(interval_ms) [metro]

Pure Data semantics you MUST respect:
  * inlet 0 is HOT (receiving there triggers computation); inlets > 0 are COLD
    (they only update stored state).
  * Send output with self.send(outlet_index, msg). Outlet 0 is the hot outlet.
  * `[f x]` semantics: hot inlet stores AND emits; cold inlet only stores; a
    hot bang emits the stored value without storing.
  * `[t b f s]` fires its outlets right-most first.
  * Never block; handle() is async and should return quickly (no long sleeps).

A valid generated node looks like this (doubles an incoming float):

  class ScaleNode(Node):
      async def handle(self, msg, inlet):
          if inlet == 0 and msg.selector == "float":
              self.send(0, Message.float_(float(msg.args[0]) * 2))

  patch = Patch()
  node = patch.add(ScaleNode())
  # wire it: patch.wire(src, src_outlet, node, 0)   or   patch.post(node, msg)

Rules for the node you generate:
  * Emit exactly ONE Node subclass. Give it a clear CamelCase name.
  * Set how many inlets/outlets it needs via __init__ (call super().__init__
    with inlets/outlets counts), and store any config as instance attributes.
  * Decide whether it is hot/cold-aware and describe inlet counts in `notes`.
  * Echo nothing: emitting happens only via self.send(). To make it visible,
    route to a [print] node in the patch (that is the caller's job).
  * If the input selector is not one you handle, just return (ignore it).
"""


def engine_context(engine: str) -> str:
    """Return the grounding text for the requested engine.

    Raises ValueError for an unknown engine name.
    """
    if engine == "dag":
        return DAG_CONTEXT
    if engine == "pdflow":
        return PDFLOW_CONTEXT
    raise ValueError(f"unknown engine {engine!r} (expected 'dag' or 'pdflow')")


def engine_preamble(engine: str) -> str:
    """A short runtime preamble (granted imports) shown to the user with code."""
    if engine == "dag":
        return "import dag"
    if engine == "pdflow":
        return "from pdflow import Node, Message, Patch\nimport asyncio"
    raise ValueError(f"unknown engine {engine!r}")
