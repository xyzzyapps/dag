# test_flow — a hands-on tutorial

`test_flow` is two small visual-programming engines plus two CLIs on top:

| Piece | What it is |
|---|---|
| `dag.py` | A lazy, memoizing **computation graph** (values are *pulled* on demand). Modeled on Foundry **Nuke** compositing graphs. |
| `pdflow.py` | A Pure Data–style **message graph** on `asyncio` (messages are *pushed* through cables). Modeled on Patch/Max/MSP. |
| `agent/` | A LangChain **node generator** — describe one node in plain English, get back working code for either engine. |
| `workbench.py` | The **interactive CLI** that ties it together: create nodes, wire them, feed inputs, and run the whole graph. |

This tutorial walks through everything, in order. Each section is runnable.

---

## Contents

1. [Setup](#1-setup)
2. [The DAG engine (`dag.py`)](#2-the-dag-engine-dagpy)
3. [The dataflow engine (`pdflow.py`)](#3-the-dataflow-engine-pdflowpy)
4. [The node agent (`agent/`)](#4-the-node-agent-agent)
5. [The workbench CLI (`workbench.py`)](#5-the-workbench-cli-workbenchpy)
6. [Testing](#6-testing)
7. [Environment variables](#7-environment-variables)
8. [Putting it all together](#8-putting-it-all-together)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Setup

The machine needs Python and the agent's dependencies live in a virtualenv.

```sh
# from the project root
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt   # Windows
# or, on POSIX:
# source .venv/bin/activate && pip install -r requirements.txt
```

`requirements.txt`:

```
langchain>=1.0
langchain-openai>=0.3
```

The engines (`dag.py`, `pdflow.py`) and the workbench need **no** third-party
packages — only the agent does. To use the agent's `create` command you also
need an OpenAI-compatible API key (see [§7](#7-environment-variables)).

---

## 2. The DAG engine (`dag.py`)

A DAG is a set of **nodes**, each with an optional `func(parents, params)`.
A node's value is computed lazily from:

- **`params`** — its own parameters, and
- **`parents`** — the computed values of the nodes it depends on (a `dict` keyed by the parent *name*).

### 2.1 The core idea

```python
import dag

d = dag.DAG()
d.add_node("gain", func=lambda parents, params: params["x"] * 2, params={"x": 1})
d.add_node("comp", func=lambda parents, params: parents["gain"] + 1)
d.add_edge("gain", "comp")

d.evaluate("comp")   # 3
```

Here `comp` reads `parents["gain"]`, which is only computed *after* we ask for
`comp`. Nothing runs until you evaluate.

### 2.2 A fuller example

```python
import dag

d = dag.DAG()

# An "input" node: no func = a plain parameter bag. The workbench sets `value`.
d.add_node("in", func=lambda p, pv: pv.get("value", 0))

# A transform: reads its own `value` param.
d.add_node("gain", func=lambda p, pv: pv.get("value", 0) * 2)

# A chained node: reads a parent by name.
d.add_node("offset", func=lambda p, pv: p["gain"] + 5)

d.add_edge("gain", "offset")

d.set_params("in", value=10)
print(d.evaluate("in"))       # 10

d.set_params("gain", value=3)   # doubling 3 = 6
print(d.evaluate("gain"))       # 6
print(d.evaluate("offset"))     # 6 + 5 = 11
```

### 2.3 Why it's special: laziness, caching, dirty propagation

- **Lazy** — `evaluate` walks parents first (topological order), so a node is
  only computed when a value is actually requested.
- **Memoized** — the result is stored on the node. Re-asking a clean node is a
  cache hit, not a recomputation.
- **Signature caching** — each node stores a hash of its inputs (func identity
  + params + parents' signatures). If the signature is unchanged, evaluation is
  skipped *even if you force recomputation*.
- **Dirty propagation** — changing a node's params (or wiring it differently)
  marks it *and every descendant* dirty. Sibling branches are untouched, so
  their cached results survive.

```python
d = dag.DAG()
d.add_node("a", func=lambda p, pv: pv["x"] * 2, params={"x": 1})
d.add_node("b", func=lambda p, pv: p["a"] + 1)
d.add_node("c", func=lambda p, pv: p["b"] * 10)
d.add_edge("a", "b")
d.add_edge("b", "c")

d.evaluate_all()                              # {"a": 2, "b": 3, "c": 30}
print(d.cache_stats())                        # hits/misses/total
print(d.nodes["a"].compute_count)             # 1

d.set_params("a", x=2)                        # invalidates a, b, c
print(d.dirty("b"), d.dirty("c"))             # True True
print(d.evaluate("c"))                        # 50  -> ((2*2)+1)*10
```

### 2.4 API summary

| Member | Purpose |
|---|---|
| `DAG.add_node(name, func=None, params=None)` | Insert a node. `func` is `(parents, params) -> value`. |
| `DAG.add_edge(parent, child)` | Declare `child` depends on `parent` (rejects self-loops/cycles). |
| `DAG.invalidate(name)` | Mark `name` + descendants dirty. |
| `DAG.set_params(name, **params)` | Update params; invalidates only if a value changed. |
| `DAG.evaluate(name)` / `DAG.value(name)` | Lazily return a node's value. |
| `DAG.evaluate_all(force=False)` | Eagerly compute every node. `force=True` re-evaluates all. |
| `DAG.dirty(name)` | Is the cached output stale? |
| `DAG.cache_stats()` | `{hits, misses, total}`. |
| `Node.compute_count` | How many times the body actually ran. |

Run its unit tests:

```sh
python dag.py
```

---

## 3. The dataflow engine (`pdflow.py`)

This is a completely different model. Instead of pulling values, **messages are
pushed** through cables. Every node is a long-lived `asyncio` task that demuxes
its inlets and dispatches messages one at a time to `handle()`.

### 3.1 The pieces

- **`Message`** — an immutable `(selector, args...)` value: `bang`, `float 42`,
  `symbol foo`, `list ...`.
- **`Inlet` / `Outlet`** — ports. Every inlet owns an unbounded `asyncio.Queue`
  (no backpressure — exactly like Pure Data).
- **`Cable`** — a directed connection `outlet -> inlet`.
- **`Node`** — a subclass of `Node` that overrides `async def handle(self, msg, inlet)`.
- **`Patch`** — a canvas that owns nodes + cables and starts/stops the graph.

### 3.2 Hot vs. cold inlets

Pure Data semantics are preserved:

- **inlet 0 is "hot"** — receiving there triggers computation.
- **inlets > 0 are "cold"** — they only update stored state.
- `[f x]` stores on its cold inlet, stores *and* emits on its hot inlet, and a
  hot bang emits the stored value without storing.

### 3.3 A minimal patch

```python
import asyncio
from pdflow import Patch, Float, Arith, MessageNode, Message, Print

async def main():
    patch = Patch("units")
    f = patch.add(Float(0.0))                        # [f 0]
    add = patch.add(Arith("+", 1))                   # [+ 1]
    msg = patch.add(MessageNode(Message.float_(7.0)))  # [msg 7]
    out = patch.add(Print("result"))                 # [print result]

    patch.wire(f, 0, add, 0)                         # f -> +1
    patch.wire(add, 0, out, 0)                       # +1 -> print
    patch.wire(msg, 0, out, 0)                       # msg -> print (fan-in)

    await patch.start()
    patch.post(f, Message.float_(41.0), inlet=1)     # store 41 in the cold inlet
    patch.post(f, Message.bang(), inlet=0)           # hot bang: 41 -> +1 -> 42
    await patch.wait_idle()                          # run until quiescent
    await patch.stop()

asyncio.run(main())
```

The `[print result]` node logs `units/[result] 42` to stdout.

### 3.4 Built-in objects

| Object | Behavior |
|---|---|
| `Passthrough` (`[bang]`) | Hot messages pass through. |
| `Float(init)` (`[f init]`) | Store-and-forward float. |
| `Arith(op, operand)` (`[+ n]` `[- n]` `[* n]` `[/ n]` `[% n]`) | Arithmetic on hot-inlet floats. |
| `Trigger(modes)` (`[t b f s]`) | Bang/float/symbol splitters, firing right-most first. |
| `Print(tag)` (`[print tag]`) | Logs messages and echoes them. |
| `MessageNode(msg)` (`[msg ...]`) | Stores a message, emits it on a hot bang. |
| `Metro(ms)` (`[metro ms]`) | Bangs its outlet every `ms` ms; a bang toggles it. |

### 3.5 The text description language

You can write a patch as Pd-flavoured text instead of hand-wiring it:

```python
import asyncio
from pdflow import parse_patch

DEMO = """\
# metronome / counter / scaler patch
[metro 500] -> [t b b]
[t b b].1 -> [f 0]
[f 0] -> [+ 1] -> [print count]
[+ 1] -> [f 0]@1
[f 0] -> [* 10] -> [print scaled]
[t b b].0 -> [print beat]
"""

async def main():
    patch = parse_patch(DEMO)
    print(patch.describe())
    await patch.start()
    await asyncio.sleep(2.0)     # let the metronome run
    await patch.stop()

asyncio.run(main())
```

Rules: each non-empty line is `A -> B -> C`; `.N` selects outlet N of the left
node; `@N` selects inlet N of the right node; identical object text is the
*same* node everywhere; `#` starts a comment.

Run its demo + deterministic unit test:

```sh
python pdflow.py
```

---

## 4. The node agent (`agent/`)

The agent turns a plain-English description of **one node** into working code
for whichever engine you choose. It's a single-shot LangChain call that grounds
the model on the engine's real API and returns a *structured* `GeneratedNode`
(name, description, code, imports, usage, notes) — not free-form text.

### 4.1 Configuration

Only OpenAI-compatible endpoints are supported. Set one of these in the env:

```sh
# OpenAI
export OPENAI_API_KEY=...
export OPENAI_MODEL=gpt-4o-mini             # optional; defaults to gpt-4o-mini

# Any OpenAI-compatible provider (e.g. DeepSeek)
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=https://api.deepseek.com
export OPENAI_MODEL=deepseek-chat

# Keyless local provider (e.g. Ollama)
export OPENAI_BASE_URL=http://localhost:11434/v1
export OPENAI_MODEL=llama3.2
```

The agent uses `langchain_openai.ChatOpenAI`, so it talks to any endpoint that
implements the OpenAI-style `/v1/chat/completions` protocol.

### 4.2 One-shot

```sh
# venv
.venv\Scripts\python.exe -m agent.cli --engine dag 'a gain node that outputs x*2'
.venv\Scripts\python.exe -m agent.cli --engine pdflow 'a metro banging every 100ms'
```

The `dag` output is a `func(parents, params)`; the `pdflow` output is a
`Node` subclass with `async def handle(self, msg, inlet)`.

### 4.3 Interactive REPL

```sh
.venv\Scripts\python.exe -m agent.cli --engine dag --interactive
```

### 4.4 Inside the package

| File | Role |
|---|---|
| `agent/agent.py` | `make_llm` (env-driven `ChatOpenAI`), `generate_node` (prompt → `with_structured_output`), `validate_code`, `render`. |
| `agent/schemas.py` | Pydantic `GeneratedNode` structured-output model. |
| `agent/context.py` | The distilled `dag` / `pdflow` API reference injected into the prompt. |
| `agent/cli.py` | The one-shot + REPL ARGPARSE entry point. |

`generate_node` is the function you'd call from code:

```python
from agent.agent import generate_node, validate_code, render

node = generate_node("double the value", engine="dag")
print(render(node, "dag"))
print(validate_code(node.code))   # [] if it parses
```

> Security: the agent itself only **prints** node code. It does not execute it.
> Only the workbench (see next section) executes generated code, and only when
> you drive the graph.

---

## 5. The workbench CLI (`workbench.py`)

The workbench is the interactive environment that ties the agent and the
engines together. You hold a **live** `dag.DAG` or `pdflow.Patch` and:

1. **Create** nodes (agent, or verbatim),
2. **Connect** them,
3. **Send** inputs,
4. **Run** the graph.

```sh
.venv\Scripts\python.exe workbench.py --engine pdflow     # interactive (default pdflow)
.venv\Scripts\python.exe workbench.py --engine dag        # start on dag
.venv\Scripts\python.exe workbench.py --engine dag "list" # one command, then exit
```

### 5.1 Commands

| Command | Does |
|---|---|
| `engine <dag\|pdflow>` | Switch engine (fresh graph). |
| `create <description>` | Generate ONE node via the agent and install it. |
| `node <name> [code]` | Install node verbatim. `node <name>` alone opens a paste block terminated by `end`. |
| `connect <src> <dst>` | Wire `src -> dst` (`add_edge` / `wire`). |
| `send <node> <value>` | Drive an input (`set_params` / post a message). |
| `run [node]` | `dag`: evaluate + print; `pdflow`: flush + print output. |
| `list` | Show the graph. |
| `help` / `quit` | Help / exit. |

Node addresses accept optional port suffixes: `name` (out0/in0), `name.N`
(outlet N), `name@N` (inlet N).

### 5.2 A full session on the `pdflow` engine

```sh
$ .venv\Scripts\python.exe workbench.py --engine pdflow
workbench (engine=pdflow, model=auto)
type 'help' for commands, 'quit' to exit

wb> node d
>> paste code for `d`, then type 'end' on its own line
class Double(Node):
    async def handle(self, msg, inlet):
        if inlet == 0 and msg.selector == 'float':
            self.send(0, Message.float_(float(msg.args[0]) * 2))
end
[node] installed d

wb> node p
>> paste code for `p`, then type 'end' on its own line
class Out(Node):
    async def handle(self, msg, inlet):
        if inlet == 0:
            self.patch.log(f"[out] {msg}")
            self.send(0, msg)
end
[node] installed p

wb> connect d p
[connect] d -> p

wb> send d 21
wb> run
[out] 42

wb> list
engine pdflow — 2 nodes, 1 cables
  d.0 -> p.0
```

The same graph using the **agent**:

```sh
wb> create a node that doubles incoming floats
[create] DoubleNode — doubles a float
# ... generated code shown ...
```

### 5.3 A session on the `dag` engine

The `dag` engine drives differently: `send <node> <value>` sets
`params["value"]`, and `run <node>` evaluates. So you can drive a standalone
transform without wiring anything:

```sh
wb> node g  def g(parents, params): return params.get('value', 0) * 2
[node] installed g

wb> node o  def o(parents, params): return parents['g'] + 5
[node] installed o

wb> connect g o
[connect] g -> o

wb> send g 10
wb> run o
o = 25.0

wb> list
engine dag — 2 nodes
  g           g           parents=-
  o           o           parents=['g']
```

> Note for `pdflow`: build and connect the whole graph *before* the first
> `send`/`run`. The patch starts lazily on the first drive, so nodes added
> afterwards won't get their tasks.

> Security: `create` and `node` execute generated code so it can actually run.
> Only use code you trust.

---

## 6. Testing

```sh
# Engine unit tests / self-tests
.venv\Scripts\python.exe dag.py                  # 9 unit tests
.venv\Scripts\python.exe pdflow.py               # deterministic unit test + metronome demo

# Mocked OpenAI-compatible pipeline test (no real API key needed)
.venv\Scripts\python.exe -m agent.test_pipeline
```

`agent/test_pipeline.py` spins up a **local HTTP server** that speaks the OpenAI
`/v1/chat/completions` protocol, points `OPENAI_BASE_URL` at it, and drives the
real `generate_node` through it. It then verifies the whole
`create → install → connect → send → run` story for **both** engines:

```
== mocking OpenAI-compatible endpoint (local stub) ==
[pass] mock OpenAI-compatible output parsed -> gain_node
[pass] dag: create via mocked model -> send 21 -> run = 42.0
[pass] pdflow: create via mocked model -> connect -> send 21 -> run prints [out] 42
all pipeline tests passed
```

---

## 7. Environment variables

| Variable | Meaning |
|---|---|
| `OPENAI_API_KEY` | API key. `not-needed` is used when only a base URL is set. |
| `OPENAI_BASE_URL` | Provider base URL; defaults to OpenAI when unset. |
| `OPENAI_MODEL` | Model name (defaults to `gpt-4o-mini`). |

Model resolution order: `OPENAI_MODEL`, then `AGENT_MODEL`, then `gpt-4o-mini`.

---

## 8. Putting it all together

Here's the intended daily loop, which mirrors how you'd actually use a node
editor:

1. **Describe a node** — `create a scalar that clamps input to [0, 1]` → the
   agent writes a `Node` subclass (or a DAG func).
2. **Install it** into the live graph.
3. **Wire it** — `connect clamp -> printer`.
4. **Feed it** — `send clamp 0.7`, then `run`.
5. **Iterate** — repeat for each node, then `list` to see the whole network.

Because the workbench holds a live engine, you can build up a graph one node at
a time, drive it, and watch results as you go — no more writing glue code.

---

## 9. Troubleshooting

**"No OpenAI-compatible provider configured."**
Set `OPENAI_API_KEY`, or set `OPENAI_BASE_URL` for a keyless local provider
(e.g. `http://localhost:11434/v1` for Ollama).

**`create` says it can't reach a real endpoint.**
Make sure the provider is running and reachable, and that the URL is the
provider's *base* (the agent appends `/chat/completions`).

**`wait_idle()` hangs in the workbench.**
You're probably driving a `pdflow` patch whose tasks were killed by a previous
`asyncio.run`. Keep the whole pdflow session inside one event loop (the
workbench does this automatically; hand-built scripts should call
`asyncio.run(...)` once around the whole flow).

**A `pdflow` node added after `send`/`run` doesn't run.**
The patch starts lazily on the first drive. Add and connect all nodes first,
then `send`/`run`.

**Generated code fails to parse.**
The agent prints `warning: generated code failed to parse` and lists the error.
Re-ask, or install the node verbatim with `node <name>` and fix it in the paste
block.
