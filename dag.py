"""A small DAG evaluation engine.

Features
--------
1. Core DAG: nodes, edges, evaluation (on-demand, topological order).
2. Lazy evaluation + memoization: a node is computed only when asked for,
   and its result is memoized on the node.
3. Dirty propagation / invalidation: when a node's params change or an
   upstream node recomputes, the node and all of its descendants are marked
   dirty. Everything else is untouched.
4. Caching keyed by input hashes / versions: each node stores a signature of
   its current inputs (its params hash + the versions/signatures of its
   parents). A recomputation is skipped when the signature is unchanged.
"""

import hashlib
import json


class DAGError(ValueError):
    """Raised for duplicate nodes, unknown nodes, or cycles."""


def fingerprint(obj):
    """Deterministic hash of a JSON-serialisable object."""
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, default=str).encode()
    ).hexdigest()


class Node:
    """A single computation unit owned by a DAG."""

    def __init__(self, name, func=None, params=None):
        self.name = name
        self.func = func            # func(parents: dict[str, object], params: dict) -> object
        self.params = dict(params or {})
        self.parents = {}           # name -> Node
        self.children = {}          # name -> Node
        self._dirty = True          # output may be stale
        self._has_value = False
        self._value = None
        self._signature = None      # hash of inputs at last computation
        self.compute_count = 0      # how many times the body actually ran


class DAG:
    def __init__(self):
        self.nodes = {}
        self._cache_hits = 0
        self._cache_misses = 0

    # ------------------------------------------------------------------ #
    # Graph construction
    # ------------------------------------------------------------------ #
    def add_node(self, name, func=None, params=None):
        if name in self.nodes:
            raise DAGError(f"duplicate node: {name}")
        self.nodes[name] = Node(name, func, params)
        return name

    def add_edge(self, parent, child):
        """Declare: `child` depends on `parent`."""
        for n in (parent, child):
            if n not in self.nodes:
                raise DAGError(f"unknown node: {n}")
        if parent == child:
            raise DAGError(f"self-loop: {parent}")
        if parent in self._descendants(child):
            raise DAGError(f"cycle detected between '{child}' and '{parent}'")
        p, c = self.nodes[parent], self.nodes[child]
        p.children.setdefault(child, c)
        c.parents.setdefault(parent, p)
        self.invalidate(child)      # dependency set changed -> child is stale
        return child

    # ------------------------------------------------------------------ #
    # Dirty propagation / invalidation
    # ------------------------------------------------------------------ #
    def _descendants(self, name):
        """All nodes reachable from `name` (including itself)."""
        seen = set()
        stack = [name]
        while stack:
            n = stack.pop()
            seen.add(n)
            for child in self.nodes[n].children.values():
                if child.name not in seen:
                    stack.append(child.name)
        return seen

    def invalidate(self, name):
        """Mark `name` and every descendant as dirty (signal propagation)."""
        if name not in self.nodes:
            raise DAGError(f"unknown node: {name}")
        for n in self._descendants(name):
            self.nodes[n]._dirty = True

    def set_params(self, name, **params):
        """Update a node's params; invalidates only if something changed."""
        node = self.nodes[name]
        changed = any(node.params.get(k) != v for k, v in params.items())
        node.params.update(params)
        if changed:
            self.invalidate(name)
        return changed

    # ------------------------------------------------------------------ #
    # Evaluation / lazy memoization
    # ------------------------------------------------------------------ #
    def _signature_of(self, node):
        """Hash of the node's current inputs: params + every parent's version."""
        parent_versions = {p.name: p._signature for p in node.parents.values()}
        func_id = getattr(node.func, "__qualname__", str(node.func))
        return fingerprint(("node", node.name, func_id, node.params, parent_versions))

    def _evaluate_node(self, name, seen=None):
        node = self.nodes.get(name)
        if node is None:
            raise DAGError(f"unknown node: {name}")
        # Evaluate parents first (implicit topological order).
        for p in node.parents.values():
            self._evaluate_node(p.name, seen)

        signature = self._signature_of(node)
        if (not node._dirty and node._has_value
                and node._signature == signature):          # cache hit
            self._cache_hits += 1
            return node

        node._value = self._compute(node)
        node._signature = signature
        node._dirty = False
        node._has_value = True
        node.compute_count += 1
        self._cache_misses += 1
        return node

    def _compute(self, node):
        if node.func is None:                               # plain parameter bag
            return dict(node.params)
        parents = {name: p._value for name, p in node.parents.items()}
        return node.func(parents, dict(node.params))

    def evaluate(self, name):
        """Lazily return the value of `name`, recomputing if dirty."""
        return self._evaluate_node(name)._value

    def value(self, name):
        return self.evaluate(name)

    def dirty(self, name):
        return self.nodes[name]._dirty

    def evaluate_all(self, force=False):
        if force:
            for n in self.nodes:
                self.invalidate(n)
        return {n: self._evaluate_node(n)._value for n in self.nodes}

    # ------------------------------------------------------------------ #
    # Cache stats
    # ------------------------------------------------------------------ #
    def cache_stats(self):
        return {
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "total": self._cache_hits + self._cache_misses,
        }


# ====================================================================== #
# Tests
# ====================================================================== #
import unittest


class TestCoreDAG(unittest.TestCase):
    def make_dag(self):
        dag = DAG()
        dag.add_node("a", func=lambda parents, params: params["x"] * 2,
                     params={"x": 1})
        dag.add_node("b", func=lambda parents, params: parents["a"] + 1)
        dag.add_node("c", func=lambda parents, params: parents["b"] * 10)
        dag.add_edge("a", "b")
        dag.add_edge("b", "c")
        return dag

    def test_basic_eval(self):
        dag = self.make_dag()
        self.assertEqual(dag.evaluate("a"), 2)
        self.assertEqual(dag.evaluate("b"), 3)
        self.assertEqual(dag.evaluate("c"), 30)
        self.assertEqual(dag.evaluate_all(), {"a": 2, "b": 3, "c": 30})

    def test_lazy_evaluation(self):
        dag = self.make_dag()
        dag.evaluate("a")
        self.assertEqual(dag.nodes["b"].compute_count, 0)
        self.assertEqual(dag.nodes["c"].compute_count, 0)
        dag.evaluate("b")
        self.assertEqual(dag.nodes["c"].compute_count, 0)

    def test_memoization(self):
        dag = self.make_dag()
        dag.evaluate_all()
        counts = {n: dag.nodes[n].compute_count for n in "abc"}
        dag.evaluate("c")                                  # nothing changed
        self.assertEqual({n: dag.nodes[n].compute_count for n in "abc"}, counts)
        self.assertGreaterEqual(dag.cache_stats()["hits"], 1)

    def test_dirty_propagation_on_param_change(self):
        dag = self.make_dag()
        dag.evaluate_all()
        changed = dag.set_params("a", x=2)
        self.assertTrue(changed)
        # Downstream is dirty *before* any evaluation happens.
        self.assertTrue(dag.dirty("b") and dag.dirty("c"))
        # Sibling-free check: only a's subtree is dirty; a is ripe again.
        self.assertTrue(dag.dirty("a"))
        self.assertEqual(dag.evaluate("c"), 50)            # ((1->2)*2+1)*10
        self.assertEqual(dag.nodes["a"].compute_count, 2)
        self.assertEqual(dag.nodes["b"].compute_count, 2)
        self.assertEqual(dag.nodes["c"].compute_count, 2)

    def test_caching_by_input_hash(self):
        dag = self.make_dag()
        dag.evaluate_all()
        dag.set_params("a", x=5)
        dag.evaluate_all()
        # Setting a param to the same value does NOT invalidate anything.
        self.assertFalse(dag.set_params("a", x=5))
        counts = {n: dag.nodes[n].compute_count for n in "abc"}   # all 2
        dag.evaluate_all()
        self.assertEqual({n: dag.nodes[n].compute_count for n in "abc"}, counts)

    def test_independent_branch_not_invalidated(self):
        dag = DAG()
        dag.add_node("root", func=lambda p, params: params["v"], params={"v": 1})
        dag.add_node("left", func=lambda p, params: p["root"] + 1)
        dag.add_node("right", func=lambda p, params: p["root"] * 100)
        dag.add_edge("root", "left")
        dag.add_edge("root", "right")
        dag.evaluate_all()
        dag.set_params("right", bonus=7)                   # leaf param, no consumers
        self.assertTrue(dag.dirty("right"))
        self.assertFalse(dag.dirty("root"))
        self.assertFalse(dag.dirty("left"))

    def test_diamond_computes_shared_parent_once(self):
        dag = DAG()
        dag.add_node("src", func=lambda p, params: 1)
        dag.add_node("b1", func=lambda p, params: p["src"] + 1)
        dag.add_node("b2", func=lambda p, params: p["src"] + 2)
        dag.add_node("out", func=lambda p, params: p["b1"] + p["b2"])
        dag.add_edge("src", "b1")
        dag.add_edge("src", "b2")
        dag.add_edge("b1", "out")
        dag.add_edge("b2", "out")
        self.assertEqual(dag.evaluate("out"), 5)
        self.assertEqual(dag.nodes["src"].compute_count, 1)

    def test_cycle_detection(self):
        dag = DAG()
        dag.add_node("a")
        dag.add_node("b")
        dag.add_node("c")
        dag.add_edge("a", "b")
        dag.add_edge("b", "c")
        with self.assertRaises(DAGError):
            dag.add_edge("c", "a")

    def test_force_reevaluate_and_cache_id(self):
        dag = self.make_dag()
        v1 = dag.evaluate("c")
        dag.evaluate_all(force=True)                       # recompute anyway
        v2 = dag.evaluate("c")
        self.assertEqual(v1, v2)
        self.assertEqual(dag.nodes["c"].compute_count, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)