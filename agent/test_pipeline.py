"""Pipeline test: mock an OpenAI-compatible endpoint and drive the workbench.

A tiny local HTTP server speaks the OpenAI ``/v1/chat/completions`` protocol;
we point ``OPENAI_BASE_URL`` at it so the real LangChain ``generate_node`` (which
calls the model API) goes through the stub. This exercises the whole path —
agent prompt -> structured output -> install -> connect -> send -> run — with
no real model key.

Run from the project root:
    .venv\\Scripts\\python.exe -m agent.test_pipeline
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agent.schemas import GeneratedNode
from agent.agent import generate_node
from workbench import Workbench, _create

DAG_NODE = {
    "node_name": "gain_node",
    "description": "doubles the value",
    "code": "def gain_node(parents, params):\n    return params.get('value', 0) * 2",
    "imports": [],
    "usage": "d.add_node('gain', func=gain_node)",
    "notes": "",
}

PDFLOW_NODE = {
    "node_name": "DoubleNode",
    "description": "doubles a float",
    "code": ("class DoubleNode(Node):\n"
             "    async def handle(self, msg, inlet):\n"
             "        if inlet == 0 and msg.selector == 'float':\n"
             "            self.send(0, Message.float_(float(msg.args[0]) * 2))"),
    "imports": [],
    "usage": "",
    "notes": "",
}

OUT_NODE_CODE = (
    "class Out(Node):\n"
    "    async def handle(self, msg, inlet):\n"
    "        if inlet == 0:\n"
    "            self.patch.log(f'[out] {msg}')\n"
    "            self.send(0, msg)"
)


class OpenAIStub:
    """A local, OpenAI-compatible chat-completions stub."""

    def __init__(self):
        self.response = None
        self.requests: list[dict] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(n).decode()
                self.server.stub.requests.append(json.loads(body))
                payload = self.server.stub.response or {}
                data = json.dumps({
                    "id": "chatcmpl-stub", "object": "chat.completion",
                    "created": 0, "model": "gpt-4o-mini",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(payload)},
                        "finish_reason": "stop",
                    }],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.stub = self
        self._port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def set(self, node_dict: dict) -> None:
        self.response = node_dict

    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._port}/v1"

    def close(self) -> None:
        self._server.shutdown()


def _serve(node_dict: dict) -> OpenAIStub:
    stub = OpenAIStub()
    stub.set(node_dict)
    os.environ["OPENAI_API_KEY"] = "sk-test"
    os.environ["OPENAI_BASE_URL"] = stub.base_url()
    os.environ["OPENAI_MODEL"] = "gpt-4o-mini"
    return stub


def test_mock_feeds_generate_node() -> None:
    stub = _serve(DAG_NODE)
    try:
        node = generate_node("double the value", "dag")
        assert isinstance(node, GeneratedNode), type(node)
        assert node.node_name == "gain_node"
        assert stub.requests, "the stub was never called"
        print("[pass] mock OpenAI-compatible output parsed ->", node.node_name)
    finally:
        stub.close()


def test_dag_create_and_drive() -> None:
    stub = _serve(DAG_NODE)
    try:
        wb = Workbench("dag")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            asyncio.run(_create(wb, ["a gain node that doubles the input"], None))
        assert "gain_node" in buf.getvalue(), buf.getvalue()

        asyncio.run(wb.send("gain_node", "21"))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            asyncio.run(wb.run("gain_node"))
        assert out.getvalue().strip() == "gain_node = 42.0", out.getvalue()
        print("[pass] dag: create via mocked model -> send 21 -> run = 42.0")
    finally:
        stub.close()


async def _pdflow_scenario() -> str:
    wb = Workbench("pdflow")
    gen = generate_node("double incoming floats", "pdflow")   # goes through the stub
    await wb.install_generated(gen.node_name, gen.code, gen.description)
    await wb.install_generated("p", OUT_NODE_CODE, "(observer)")
    await wb.connect("DoubleNode", "p")
    await wb.send("DoubleNode", "21")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        await wb.run()
    await wb.stop()
    return buf.getvalue()


def test_pdflow_create_connect_drive() -> None:
    stub = _serve(PDFLOW_NODE)
    try:
        out = asyncio.run(_pdflow_scenario())
        assert "[out] 42" in out, out
        print("[pass] pdflow: create via mocked model -> connect -> send 21 -> run prints [out] 42")
    finally:
        stub.close()


def main() -> None:
    print("== mocking OpenAI-compatible endpoint (local stub) ==")
    test_mock_feeds_generate_node()
    test_dag_create_and_drive()
    test_pdflow_create_connect_drive()
    print("all pipeline tests passed")


if __name__ == "__main__":
    main()
