"""对话（Agent）：单会话持久历史、上下文裁剪、工具循环与接口。"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from pathlib import Path

from tools.launcher import agent
from tools.launcher import config


class FakeChat:
    """Returns scripted chat-completions responses; records the requests it sees."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests: list[dict] = []

    async def __call__(self, request):
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("unexpected extra chat round")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def tool_call(name, arguments, call_id="call_1"):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


def response_with_tool(name, arguments, call_id="call_1"):
    return {"choices": [{"message": {
        "role": "assistant", "content": "", "tool_calls": [tool_call(name, arguments, call_id)]}}]}


def response_with_text(text, reasoning=None, timings=None):
    message = {"role": "assistant", "content": text}
    if reasoning:
        message["reasoning_content"] = reasoning
    out: dict = {"choices": [{"message": message}]}
    if timings:
        out["timings"] = timings
    return out


def test_history_persists_and_restores(tmp_path: Path) -> None:
    history = agent.ChatHistory(tmp_path)
    history.append({"role": "user", "content": "hi"})
    history.append({"role": "assistant", "content": "hello", "steps": [],
                    "timings": {"predicted_per_second": 100}})
    assert (tmp_path / "chat" / "session.json").is_file()
    restored = agent.ChatHistory(tmp_path)
    assert [m["content"] for m in restored.messages] == ["hi", "hello"]
    assert restored.messages[0]["role"] == "user"
    assert restored.updated_at is not None
    restored.clear()
    assert agent.ChatHistory(tmp_path).messages == []


def test_history_keeps_the_newest_max_messages(tmp_path: Path) -> None:
    history = agent.ChatHistory(tmp_path)
    for index in range(agent.MAX_MESSAGES + 5):
        history.append({"role": "user", "content": f"m{index}"})
    assert len(history.messages) == agent.MAX_MESSAGES
    assert history.messages[0]["content"] == "m5"
    assert agent.ChatHistory(tmp_path).messages[-1]["content"] == f"m{agent.MAX_MESSAGES + 4}"


def test_build_context_keeps_recent_history_within_budget() -> None:
    messages = [{"role": "system", "content": "ignored"}]
    for index in range(40):
        messages.append({"role": "user" if index % 2 == 0 else "assistant",
                         "content": f"x{index}"})
    context = agent.build_context(messages)
    assert context[0] == {"role": "system", "content": agent.SYSTEM_PROMPT}
    assert len(context) == 1 + agent.CONTEXT_MESSAGES
    assert context[-1]["content"] == "x39"
    assert context[1]["content"] == f"x{40 - agent.CONTEXT_MESSAGES}"
    assert all(item["role"] in ("user", "assistant") for item in context[1:])

    huge = [{"role": "user", "content": "a" * (agent.CONTEXT_CHARS + 10)}]
    context = agent.build_context(huge)
    assert context[-1]["content"].startswith("a")  # the newest message is always sent


def test_run_agent_calls_a_tool_then_answers(tmp_path: Path) -> None:
    history = agent.ChatHistory(tmp_path)
    fake = FakeChat([
        response_with_tool("launcher_catalog", {"query": "qwen4"}),
        response_with_text("回答", reasoning="想一想", timings={"predicted_per_second": 12.5}),
    ])
    ctx = agent.ToolContext(catalog=[{
        "label": "Qwen4-35B-A3B UD-IQ4_XS", "repo": "WaveCut/x", "filename": "x.ninfer",
        "size_gb": 21.64, "preset": "p", "note": "n"}])

    async def scenario():
        return await agent.run_agent(history, "哪些 Qwen4 可下？", chat=fake, ctx=ctx)

    message = asyncio.run(scenario())
    assert message["role"] == "assistant" and message["content"] == "回答"
    assert message["reasoning"] == "想一想"
    assert message["timings"]["predicted_per_second"] == 12.5
    assert len(message["steps"]) == 1
    assert message["steps"][0]["tool"] == "launcher_catalog"
    assert "Qwen4-35B-A3B UD-IQ4_XS" in message["steps"][0]["result_preview"]
    assert "tools" in fake.requests[0] and len(fake.requests) == 2
    # The tool round is passed back as an assistant tool_calls message + a tool message.
    second = fake.requests[1]["messages"]
    assert any(m.get("role") == "tool" and m.get("tool_call_id") == "call_1" for m in second)
    assert any(m.get("role") == "assistant" and m.get("tool_calls") for m in second)
    assert [m["role"] for m in history.messages] == ["user", "assistant"]
    assert agent.ChatHistory(tmp_path).messages[-1]["content"] == "回答"


def test_run_agent_reports_an_unknown_tool_back_to_the_model(tmp_path: Path) -> None:
    history = agent.ChatHistory(tmp_path)
    fake = FakeChat([
        response_with_tool("no_such_tool", {}),
        response_with_text("好的"),
    ])

    async def scenario():
        return await agent.run_agent(history, "ping", chat=fake, ctx=agent.ToolContext())

    message = asyncio.run(scenario())
    assert message["content"] == "好的"
    assert message["steps"][0]["tool"] == "no_such_tool"
    assert "unknown tool" in message["steps"][0]["result_preview"]


def test_run_agent_falls_back_when_tools_are_rejected(tmp_path: Path) -> None:
    history = agent.ChatHistory(tmp_path)
    fake = FakeChat([
        agent.ChatError("HTTP 400: tools unsupported", tools_rejected=True),
        response_with_text("plain"),
    ])

    async def scenario():
        return await agent.run_agent(history, "hi", chat=fake, ctx=agent.ToolContext(), use_tools=True)

    message = asyncio.run(scenario())
    assert message["content"] == "plain"
    assert "tools" in fake.requests[0]
    assert "tools" not in fake.requests[1]


def test_run_agent_stops_at_the_round_limit(tmp_path: Path) -> None:
    history = agent.ChatHistory(tmp_path)
    fake = FakeChat(
        [response_with_tool("launcher_status", {}, f"call_{i}") for i in range(5)]
        + [response_with_text("never")])

    async def scenario():
        return await agent.run_agent(history, "go", chat=fake, ctx=agent.ToolContext(), max_rounds=2)

    message = asyncio.run(scenario())
    assert len(fake.requests) == 2
    assert len(message["steps"]) == 2
    assert message["content"]


def test_tools_read_the_context() -> None:
    ctx = agent.ToolContext(
        manager=SimpleNamespace(
            state="ready", host="127.0.0.1", port=9999,
            snapshot=lambda: {
                "state": "ready", "pid": 42, "host": "127.0.0.1", "port": 9999,
                "argv": ["ninfer-serve", "E:/models/x.ninfer", "--model-id", "m1"],
                "uptime_s": 3.0}),
        gpu=lambda: {"ok": True, "name": "RTX", "total_mib": 32760, "used_mib": 1000,
                     "free_mib": 31760, "util_percent": 5, "temp_c": 40},
        logbus=SimpleNamespace(tail=lambda n: [{"text": f"line {i}"} for i in range(n)]),
        models_roots=[],
        catalog=[{"label": "Qwen4-35B-A3B UD-IQ4_XS", "note": "n", "repo": "r", "filename": "f",
                  "preset": "p", "group": "Qwen4-35B-A3B", "size_gb": 21.64}],
    )
    status = asyncio.run(agent.call_tool(ctx, "launcher_status", {}))
    assert status["state"] == "ready" and status["model_id"] == "m1"
    assert status["gpu"]["name"] == "RTX"
    logs = asyncio.run(agent.call_tool(ctx, "launcher_logs", {"lines": 3}))
    assert logs["lines"] == ["line 0", "line 1", "line 2"]
    catalog = asyncio.run(agent.call_tool(ctx, "launcher_catalog", {"query": "qwen4"}))
    assert catalog["matches"][0]["label"] == "Qwen4-35B-A3B UD-IQ4_XS"
    assert asyncio.run(agent.call_tool(ctx, "launcher_models", {}))["count"] == 0
    assert asyncio.run(agent.call_tool(ctx, "launcher_metrics", {}))["ok"] is False


def test_chat_endpoints_persist_history(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient
    from tools.launcher import launcher as launcher_app

    store = config.Store(home=tmp_path)
    app = launcher_app.build_app(store, 8199)
    app.state.manager.state = "ready"

    async def fake_run_agent(history, content, **kwargs):
        history.append({"role": "user", "content": content})
        return history.append({"role": "assistant", "content": "reply:" + content})

    monkeypatch.setattr(launcher_app.agent, "run_agent", fake_run_agent)
    client = TestClient(app)
    assert client.get("/api/chat/history").json()["messages"] == []
    result = client.post("/api/chat/send", json={"content": "hi"})
    assert result.status_code == 200, result.text
    payload = result.json()
    assert [m["content"] for m in payload["messages"]] == ["hi", "reply:hi"]
    assert payload["message"]["content"] == "reply:hi"
    assert [m["content"] for m in client.get("/api/chat/history").json()["messages"]] == ["hi", "reply:hi"]
    assert agent.ChatHistory(tmp_path).messages[-1]["content"] == "reply:hi"
    assert client.post("/api/chat/clear").json()["messages"] == []
    assert client.post("/api/chat/send", json={"content": "  "}).status_code == 400
