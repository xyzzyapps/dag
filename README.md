![Built by DeepSeek](https://img.shields.io/badge/Built%20by-DeepSeek-4D6BFE?style=flat-square)

# dag.py — a small DAG evaluation engine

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

## Tests

```sh
python dag.py       # 9 unit tests
```