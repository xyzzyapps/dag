"""Agent construction and the code-generation pipeline.

The agent is a small, single-shot LangChain call (no tool loop): it grounds the
LLM on the engine's real API, tells it to produce exactly one node, and returns
a structured :class:`GeneratedNode`. The generated code is validated
syntactically with :func:`compile` before it is shown.

Model selection is env-driven so the same CLI works with different providers:

  * OPENAI_API_KEY    -> ChatOpenAI     (AGENT_MODEL or gpt-4o-mini)
  * ANTHROPIC_API_KEY -> ChatAnthropic  (AGENT_MODEL or claude-sonnet-4-...)
  * neither           -> raises a helpful RuntimeError.
"""

from __future__ import annotations

import os

from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate

from .context import engine_context, engine_preamble
from .schemas import GeneratedNode

PROMPT = ChatPromptTemplate.from_messages(
    [
        HumanMessagePromptTemplate.from_template(
            "{context}\n\n"
            "---\n\n"
            "Write the code for ONE node.\n"
            "User request: {request}\n\n"
            "Return the structured answer: a node name, a one-line description, "
            "the complete standalone code for exactly one node, any extra "
            "imports it needs, a short wiring snippet, and notes on inlet/outlet "
            "counts or defaults."
        )
    ]
)


def make_llm(model: str | None = None):
    """Build a chat model from the available environment credentials."""
    model = model or os.environ.get("AGENT_MODEL") or ""
    if os.environ.get("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model or "gpt-4o-mini", temperature=0, timeout=120)
    if os.environ.get("ANTHROPIC_API_KEY"):
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model or "claude-sonnet-4-20250514", temperature=0, timeout=120
        )
    raise RuntimeError(
        "No LLM credentials found. Set OPENAI_API_KEY or ANTHROPIC_API_KEY "
        "(optionally AGENT_MODEL to pick a model)."
    )


def validate_code(code: str) -> list[str]:
    """Return a list of syntax errors (empty if the code is valid).

    This only *parses* the code; it never executes it.
    """
    try:
        compile(code, "<generated-node>", "exec")
        return []
    except SyntaxError as exc:
        return [f"line {exc.lineno}: {exc.msg}"]


def generate_node(request: str, engine: str, model: str | None = None) -> GeneratedNode:
    """One-shot: produce a single node for the given engine + request."""
    llm = make_llm(model)
    context = engine_context(engine)

    # langchain 1.x: plain ChatModel + structured output (Pydantic v2 native).
    structured = llm.with_structured_output(GeneratedNode)
    chain = PROMPT | structured

    result = chain.invoke({"context": context, "request": request})
    if not isinstance(result, GeneratedNode):
        result = GeneratedNode(**result)
    return result


def render(node: GeneratedNode, engine: str) -> str:
    """Render a generated node as a presentable CLI block."""
    lines: list[str] = []
    lines.append(f"// {node.node_name}: {node.description}")
    lines.append("")
    if node.imports:
        lines.extend(node.imports)
    lines.append(engine_preamble(engine))
    lines.append("")
    lines.append(node.code)
    if node.usage:
        lines.append("")
        lines.append("# usage")
        lines.append(node.usage)
    if node.notes:
        lines.append("")
        lines.append(f"# notes: {node.notes}")
    return "\n".join(lines)
