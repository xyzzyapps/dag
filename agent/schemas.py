"""Structured-output models for the node-generating agent.

The agent returns a :class:`GeneratedNode` instead of free-form text, so the
CLI can reliably extract the implementation code and render it. Because the
body of the generated node is treated as *text* (not executed), the model is
deliberately tolerant of syntax the LLM might emit.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class GeneratedNode(BaseModel):
    """The single node the agent produced."""

    node_name: str = Field(
        description="Short snake_case identifier for the node, e.g. 'gain_node'."
    )
    description: str = Field(
        description="One-line human-readable description of what the node does."
    )
    code: str = Field(
        description=(
            "The complete, standalone implementation for exactly ONE node. "
            "For --engine dag, provide the func callable body (a function that "
            "takes (parents, params)). For --engine pdflow, provide a Node "
            "subclass with an async handle(self, msg, inlet)."
        )
    )
    imports: list[str] = Field(
        default_factory=list,
        description=(
            "Any extra import statements (as full lines, e.g. 'import math') "
            "the code needs, excluding the engine imports which are granted "
            "automatically. Empty when none are needed."
        ),
    )
    usage: str = Field(
        default="",
        description=(
            "A short snippet showing how to wire this node into the engine "
            "(an add_node call for dag, or patch.add()/patch.wire() for pdflow)."
        ),
    )
    notes: str = Field(
        default="",
        description="Optional caveats: inlet/outlet counts, hot/cold semantics, defaults, etc.",
    )
