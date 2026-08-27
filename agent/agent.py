"""Agent construction and the code-generation pipeline.

The agent is a small, single-shot LangChain call (no tool loop): it grounds the
LLM on the engine's real API, tells it to produce exactly one node, and returns
a structured :class:`GeneratedNode`. The generated code is validated
syntactically with :func:`compile` before it is shown.

Only **OpenAI-compatible providers** are supported. ``ChatOpenAI`` talks to any
endpoint exposing an OpenAI-style ``/v1/chat/completions`` API — OpenAI itself,
Ollama, DeepSeek, OpenRouter, Groq, vLLM, LM Studio, and friends. Configuration
is env-driven:

  * OPENAI_API_KEY    — the API key (dummy "not-needed" for local/keyless).
  * OPENAI_BASE_URL   — full base URL for a non-OpenAI provider, e.g.
                        ``http://localhost:11434/v1`` for Ollama or
                        ``https://api.deepseek.com`` for DeepSeek.
  * OPENAI_MODEL      — model name (falls back to AGENT_MODEL, then gpt-4o-mini).

If neither OPENAI_API_KEY nor OPENAI_BASE_URL is set, a helpful RuntimeError is
raised.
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
    """Build an OpenAI-compatible chat model from the environment.

    Uses ``ChatOpenAI``, which talks to any OpenAI-style chat-completions
    endpoint. Configuration is read from the environment:

    * ``OPENAI_BASE_URL`` — provider base URL (OpenAI default if unset). For a
      keyless local provider such as Ollama set this to e.g.
      ``http://localhost:11434/v1``.
    * ``OPENAI_API_KEY``  — the key; defaults to a dummy for keyless providers.
    * ``OPENAI_MODEL`` / ``AGENT_MODEL`` — the model name.
    """
    model = (
        model
        or os.environ.get("OPENAI_MODEL")
        or os.environ.get("AGENT_MODEL")
        or "gpt-4o-mini"
    )
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL")
    if not api_key and not base_url:
        raise RuntimeError(
            "No OpenAI-compatible provider configured. Set OPENAI_API_KEY "
            "(and OPENAI_BASE_URL for non-OpenAI providers), or just "
            "OPENAI_BASE_URL for a keyless local provider like Ollama. "
            "Set OPENAI_MODEL to pick the model."
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model,
        temperature=0,
        timeout=120,
        api_key=api_key or "not-needed",
        base_url=base_url or None,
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
