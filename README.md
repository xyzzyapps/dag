![Built by DeepSeek](https://img.shields.io/badge/Built%20by-DeepSeek-4D6BFE?style=flat-square)

# test_flow — small visual-programming engines

Two minimal, dependency-driven engines that model the ideas behind two very
different kinds of node-based systems — a DAG evaluation engine (`dag.py`) and
a Pure Data–style dataflow engine (`pdflow.py`).

| Module | Models | Model |
|---|---|---|
| `dag.py` | A lazy, memoizing computation graph with dirty propagation | Foundry **Nuke** (compositing), spreadsheet graphs |
| `pdflow.py` | A concurrent message-passing dataflow engine on asyncio | **Pure Data** / Max/MSP patch cables |

---

## dag.py — a small DAG evaluation engine

A minimal, dependency-ordered computation graph with lazy evaluation,
incremental invalidation, and hash-keyed caching. Modeled on the core ideas
behind node-based compositing graphs (e.g. Foundry **Nuke**), but stripped down
to the pure engine: no image data, no memory management, no time, no UI.

```python
import dag

d = dag.DAG()
d.add_node("gain", func=lambda parents, params: params["x"] * 2, params={"x": 1})
d.add_node("comp", func=lambda parents, params: parents["gain"] + 1)
d.add_edge("gain", "comp")

d.evaluate("comp")   # 3
```

---

## Features

1. **Core DAG** — nodes, directed edges, cycle/duplicate detection, and
   implicit topological evaluation (parents are evaluated before children).
2. **Lazy evaluation + memoization** — a node is computed only when its value
   is requested, and the result is remembered until invalidated.
3. **Dirty propagation** — changing a node's params marks it *and every
   descendant* dirty; sibling subtrees are untouched and their cached results
   survive.
4. **Signature-based caching** — each node stores a hash of its inputs
   (func identity + params + parents' signatures). An evaluation is skipped
   when the signature is unchanged — even after forced invalidation.

## API

| Member | Description |
|---|---|
| `DAG.add_node(name, func=None, params=None)` | Insert a node. `func(parents: dict[str, object], params: dict) -> object`. No `func` = plain parameter bag returning `params`. |
| `DAG.add_edge(parent, child)` | Declare `child` depends on `parent`; rejects self-loops, cycles, unknown names; invalidates `child` since the dependency set changed. |
| `DAG.invalidate(name)` | Mark `name` and all descendants dirty (signal propagation). |
| `DAG.set_params(name, **params)` | Update params; invalidates only if a value actually changed. Returns whether anything changed. |
| `DAG.evaluate(name)` / `DAG.value(name)` | Lazily return `name`'s current value. |
| `DAG.evaluate_all(force=False)` | Eagerly compute every node. `force=True` invalidates everything first. |
| `DAG.dirty(name)` | True if `name`'s cached output is stale. |
| `DAG.cache_stats()` | `{hits, misses, total}` across the lifetime of the DAG. |
| `Node.compute_count` | How many times the body actually ran (not cache hits). |

## How evaluation works

`evaluate(name)` walks parents first (topological order), then compares the
node's current input signature against the signature stored at its last
computation:

- **Cache hit** — signature matches and the node isn't dirty: return the memoized result.
- **Miss / dirty** — run `func`, store the new value *and* signature, reset the dirty flag.

Dirty flags are *eager* (propagated on mutation), computation is *lazy*
(happens on demand). This is the classic "spreadsheet / compositing graph"
split: signals flow down cheaply, results flow up only when asked.

---

## What Nuke implements on top of this

`dag.py` is precisely the skeleton a real compositing graph like **Nuke**
grows on, but Nuke's nodes add almost everything else:

| Idea in `dag.py` | What Nuke builds on top of it |
|---|---|
| Node + `func` | **A node-type system**: hundreds of operators (Read, Write, Blur, Merge, Grade, …), Python and BlinkScript nodes, gizmos/groups that wrap a sub-DAG as one reusable node. |
| node `params` | **Knobs**: typed, widget-backed parameters with ranges, defaults, per-knob dirty tracking, animation curves, expressions, and cross-node knob links. |
| Lazy evaluation | The viewer only pulls the views/regions/frames you look at; the render pulls the rest. |
| Dirty propagation | Per-knob + **per-frame** invalidation as you scrub time or drag a slider — Nuke's graph is evaluated on a time axis, so a frame is an extra input dimension. |
| Signature hash caching | Tile-based caching: Nuke keys cached image tiles by an input hash (the same principle) but on **bounded memory** — it caches *partial* results (tiles, scanlines) and LRU-evicts; `dag.py` memoizes whole objects for the life of the DAG. |
| — (absent) | **Domain data**: multi-channel images (RGBA + layers + depth + motion vectors), format/resolution propagation, per-node bounding boxes, and region-of-interest ("what crop does this node actually need?") computation. |
| Binary edge | **Arbitrary / optional inputs**: Merge has A+B+mask, multi-input nodes, variant inputs, hidden aux inputs. |
| Single-threaded recursion | **Scheduling**: parallel node/tile/frame evaluation across cores, priority caches, an interactive live render that keeps upstream partial results warm. |
| — (absent) | **Interactivity & persistence**: timeline and viewer caches, undo/redo, `.nk` serialization, proxy vs. full-res mode (a global forced invalidation), expressions/links that re-propagate on knob edit. |

So the honest answer: **the lazy memoizing DAG with dirty propagation and
input-hash caching is exactly the part you'd reuse** — it's what Nuke's graph
conceptually is before you add images, memory management, time, threading, and
knobs. Everything after that in Nuke ("what it implements on top") is listed
above.

---

## pdflow.py — a tiny Pure Data–style dataflow engine

A tiny Pure Data–style dataflow engine built on `asyncio`. Where `dag.py` is a
*computation* graph (values pulled on demand), `pdflow.py` is a *message* graph
(messages pushed through cables as they arrive). Every node is a long-lived
coroutine that demuxes its inlets and dispatches one message at a time to its
`handle()`.

```python
import asyncio
from pdflow import Patch, Float, Arith, MessageNode, Message, Print

async def main():
    patch = Patch("units")
    f = patch.add(Float(0.0))              # [f 0]
    add = patch.add(Arith("+", 1))         # [+ 1]
    msg = patch.add(MessageNode(Message.float_(7.0)))  # [msg 7]
    out = patch.add(Print("result"))       # [print result]

    patch.wire(f, 0, add, 0)               # f -> +1
    patch.wire(add, 0, out, 0)             # +1 -> print
    patch.wire(msg, 0, out, 0)             # msg -> print (fan-in on print.in0)

    await patch.start()
    patch.post(f, Message.float_(41.0), inlet=1)   # store 41 in the cold inlet
    patch.post(f, Message.bang(), inlet=0)         # hot bang: 41 -> +1 -> 42
    await patch.wait_idle()                        # run until quiescent
    await patch.stop()

asyncio.run(main())
# [pdflow units] ... (see below)
```

## Concepts

| Piece | Role |
|---|---|
| `Message` | A Pd message: a `selector` (`bang`, `float`, `symbol`, `list`, …) plus args. Immutable. |
| `Inlet` / `Outlet` | Typed ports. Every inlet owns an unbounded `asyncio.Queue` (no backpressure — just like Pure Data). |
| `Cable` | A directed connection `outlet -> inlet`. Disconnectable. |
| `Node` | A processing unit subclassing `Node` and overriding `handle(msg, inlet)`. |
| `Patch` | A canvas owning nodes + cables; `start()`, `stop()`, `wait_idle()`. |

## Pure Data semantics kept

- **Hot / cold inlets** — inlet 0 is "hot": receiving there triggers
  computation. Inlets > 0 are "cold": they only update stored state.
- **`[t b b]` discharge order** — outlets fire *right-most first*.
- **`[f x]`** — stores on its cold inlet; stores *and* emits on its hot inlet;
  a hot bang emits the stored value without storing.
- **FIFO message order** — connections are queues, so order along any single
  path is preserved; nodes run concurrently with each other.

## Execution model

Each `Node` is a long-lived task that demuxes its inlets with `asyncio.wait`
and dispatches one message at a time to `handle()`. Connections are FIFO queues;
`patch.post(...)` injects messages from outside and
`await patch.wait_idle()` runs the graph until quiescent (deterministic tests),
or run the built-in `[metro]` for a living, self-driving patch.

## Built-in objects (a small Pd-ish library)

| Object | Behavior |
|---|---|
| `[bang]` / `Passthrough` | Hot messages pass straight through to outlet 0. |
| `[f init]` / `Float` | Store-and-forward float. |
| `[+ n]` `[- n]` `[* n]` `[/ n]` `[% n]` / `Arith` | Arithmetic on hot inlet floats. |
| `[t b f s]` / `Trigger` | Bang/float/symbol splitters; right-most first. |
| `[print tag]` / `Print` | Logs messages to the patch log sink and echoes them. |
| `[msg ...]` / `MessageNode` | Stores a message, emits it on a hot bang. |
| `[metro ms]` / `Metro` | Bangs its outlet every `ms` ms; toggled by a bang on its inlet. |

## Text description language

`parse_patch(src)` builds a patch from Pd-flavoured text lines. Every
non-empty line is a chain `A -> B -> C`; `.N` selects outlet N of the left
node, `@N` selects inlet N of the right node, identical object text (e.g.
`[f 0]`) is the *same* node everywhere, and `#` starts a comment.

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
    await patch.start()
    await asyncio.sleep(2.0)   # let the metronome run
    await patch.stop()

asyncio.run(main())
```

---

## node agent — a LangChain CLI that writes one node

`agent/` is a small LangChain CLI. You describe a **single node** in plain
language and it emits the implementation for exactly one node, grounded on the
real API of whichever engine you target. It never executes generated code — it
only prints it.

```sh
# one-shot
python -m agent.cli --engine dag 'a gain node that outputs x*2'
python -m agent.cli --engine pdflow 'a metro banging every 100ms'

# interactive REPL
python -m agent.cli --engine dag --interactive
```

Set an OpenAI-compatible provider. The agent only targets OpenAI-compatible
endpoints (`/v1/chat/completions`), so it works with OpenAI, Ollama, DeepSeek,
OpenRouter, Groq, vLLM, LM Studio, and friends:

```sh
# OpenAI
export OPENAI_API_KEY=...
export OPENAI_MODEL=gpt-4o-mini          # optional (defaults to gpt-4o-mini)

# Any OpenAI-compatible provider (e.g. DeepSeek)
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=https://api.deepseek.com
export OPENAI_MODEL=deepseek-chat

# Keyless local provider (e.g. Ollama)
export OPENAI_BASE_URL=http://localhost:11434/v1
export OPENAI_MODEL=llama3.2
```

| Variable | Meaning |
|---|---|
| `OPENAI_API_KEY` | API key (a dummy `not-needed` is used when only `OPENAI_BASE_URL` is set). |
| `OPENAI_BASE_URL` | Provider base URL; defaults to the OpenAI endpoint when unset. |
| `OPENAI_MODEL` / `AGENT_MODEL` | Model name (defaults to `gpt-4o-mini`). |

| File | Role |
|---|---|
| `agent/cli.py` | `argparse` entry point — one-shot and REPL modes. |
| `agent/agent.py` | Builds the chat model, wires the prompt to `with_structured_output`, and validates the generated code with `compile()` (parse-only, never executed). |
| `agent/schemas.py` | Pydantic structured output (`GeneratedNode`) so the code is reliably extractable. |
| `agent/context.py` | Distilled API reference for `dag` / `pdflow`, injected into the prompt so the output matches the real engine. |

Example output for the `dag` engine:

```python
// gain_node: doubles a float parameter

import dag

def gain_node(parents, params):
    return params["x"] * 2

# usage
d.add_node("gain", func=gain_node, params={"x": 1})
```

---

## workbench — build and drive a whole graph from the CLI

`workbench.py` is the interactive CLI that ties it together: you **create**
nodes (via the agent, or verbatim), **connect** them, **send** inputs, and
**run** the whole graph. It holds a live `dag.DAG` or `pdflow.Patch` and drives
whichever engine is active — no abstraction layer.

```sh
python workbench.py --engine pdflow        # interactive REPL (default engine pdflow)
python workbench.py --engine dag           # start on the dag engine
python workbench.py --engine dag "list"    # run a single command then exit
```

### Commands

| Command | Does |
|---|---|
| `engine <dag\|pdflow>` | Switch the engine (starts a fresh graph). |
| `create <description>` | Generate ONE node via the agent and install it. |
| `node <name> [code]` | Install a node verbatim. With no inline code, paste a block terminated by `end`. |
| `connect <src> <dst>` | Wire `src -> dst` (`add_edge` / `wire`). |
| `send <node> <value>` | Drive an input (`set_params` / post a message). |
| `run [node]` | `dag`: evaluate + print; `pdflow`: flush + print output. |
| `list` | Show the graph (nodes/parents, or cables). |
| `help` / `quit` | Help / exit. |

Node addresses take optional port suffixes, matching the pdflow parser:
`name` (out0/in0), `name.N` (outlet N), `name@N` (inlet N).

### A session

```sh
$ python workbench.py --engine pdflow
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
```

For the `dag` engine, `send <node> <value>` sets `params["value"]` and
`run <node>` evaluates it — so a standalone transform can be driven without
connecting anything.

Security note: `create`/`node` execute the generated code so it can actually be
installed and driven. Only use code you trust.

## Tests

```sh
python dag.py                      # dag.py    — 9 unit tests
python pdflow.py                   # pdflow.py — deterministic unit test + metronome demo
python -m agent.test_pipeline      # mocked OpenAI-compatible endpoint, runs create/connect/send/run
```