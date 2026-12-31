"""对话（Agent）：单会话持久历史、上下文裁剪、工具循环与接口。"""

from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace
from pathlib import Path

import pytest

from tools.launcher import agent
from tools.launcher import config


PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"test-image-body"


def image_data_url(raw: bytes = PNG_BYTES, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


class FakeChat:
    """Returns scripted chat-completions responses; records the requests it sees."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests: list[dict] = []

    async def __call__(self, request, emit=None):
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("unexpected extra chat round")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return await item(emit)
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


def test_build_context_attaches_only_recent_images() -> None:
    messages = []
    for turn in range(3):
        messages.append({
            "role": "user", "content": f"m{turn}",
            "images": [{"id": f"{turn:032x}", "mime": "image/png"}] * 4,
        })
        messages.append({"role": "assistant", "content": f"a{turn}"})
    fake_url = "data:image/png;base64,AA=="
    loader = lambda image: fake_url  # noqa: E731
    context = agent.build_context(messages, image_loader=loader)
    users = [item for item in context if item["role"] == "user"]
    parts = [
        part for item in users if isinstance(item["content"], list)
        for part in item["content"] if part.get("type") == "image_url"
    ]
    assert len(parts) == agent.MAX_IMAGES_PER_CONTEXT
    # The oldest selected image turn keeps its text but loses the excess attachments.
    assert users[0]["content"] == "m0"
    assert users[-1]["content"][0] == {"type": "text", "text": "m2"}
    assert users[-1]["content"][1] == {"type": "image_url", "image_url": {"url": fake_url}}

    without_images = agent.build_context(messages, include_images=False, image_loader=loader)
    assert all(isinstance(item["content"], str) for item in without_images[1:])


def test_image_validation_rejects_bad_data_urls(tmp_path: Path) -> None:
    mime, raw = agent.decode_image_data_url(image_data_url())
    assert mime == "image/png" and raw == PNG_BYTES
    bad_values = [
        "not-a-data-url",
        "data:text/plain;base64,YQ==",
        "data:image/png;base64,***",
        "data:image/png;base64,",
        image_data_url(b"not a png"),
        image_data_url(b"GIF89a-bytes", "image/png"),
    ]
    for value in bad_values:
        with pytest.raises(ValueError):
            agent.decode_image_data_url(value)
    with pytest.raises(ValueError, match="最多"):
        agent.ChatHistory(tmp_path).save_images(
            [{"name": "x.png", "data_url": image_data_url()}] * (agent.MAX_IMAGES_PER_MESSAGE + 1))


def test_history_stores_images_outside_session_json_and_clears_them(tmp_path: Path) -> None:
    history = agent.ChatHistory(tmp_path)
    stored = history.save_images([{"name": "../shot.png", "data_url": image_data_url()}])
    image = stored[0]
    path = history.images_dir / f"{image['id']}.png"
    assert image["name"] == "shot.png" and image["mime"] == "image/png"
    assert path.is_file()
    assert history.image_file(image["id"]) == (path, "image/png")
    assert history.image_data_url(image) == image_data_url()
    history.append({"role": "user", "content": "see", "images": stored})
    session_text = history.path.read_text(encoding="utf-8")
    assert base64.b64encode(PNG_BYTES).decode("ascii") not in session_text
    history.clear()
    assert not path.exists()


def test_run_agent_sends_image_only_turn_and_rolls_back_failures(tmp_path: Path) -> None:
    history = agent.ChatHistory(tmp_path)
    stored = history.save_images([{"name": "shot.png", "data_url": image_data_url()}])
    fake = FakeChat([response_with_text("一只猫")])

    async def success():
        return await agent.run_agent(
            history, "", images=stored, chat=fake, ctx=agent.ToolContext(), use_tools=False)

    message = asyncio.run(success())
    assert message["content"] == "一只猫"
    assert fake.requests[0]["max_tokens"] == 8192
    content = fake.requests[0]["messages"][-1]["content"]
    assert content == [{
        "type": "image_url",
        "image_url": {"url": image_data_url()},
    }]
    assert history.messages[0]["images"] == stored

    failed_history = agent.ChatHistory(tmp_path / "failed")
    failed_images = failed_history.save_images(
        [{"name": "shot.png", "data_url": image_data_url()}])
    failed_chat = FakeChat([agent.ChatError("HTTP 400: vision_disabled")])
    with pytest.raises(agent.ChatError):
        asyncio.run(agent.run_agent(
            failed_history, "看图", images=failed_images, chat=failed_chat,
            ctx=agent.ToolContext(), use_tools=False))
    assert failed_history.messages == []
    assert not list(failed_history.images_dir.glob("*"))


def test_chat_capability_endpoint_reports_vision(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient
    from tools.launcher import launcher as launcher_app

    store = config.Store(home=tmp_path)
    app = launcher_app.build_app(store, 8199)
    client = TestClient(app)
    stopped = client.get("/api/chat/capabilities").json()
    assert stopped["ok"] is False and stopped["vision"] is False
    assert "serve 未就绪" in stopped["reason"]

    app.state.manager.state = "ready"

    async def vision_model(manager):
        return {"id": "vision-model", "modalities": {"vision": True}}

    monkeypatch.setattr(launcher_app, "_serve_model", vision_model)
    capability = client.get("/api/chat/capabilities").json()
    assert capability["ok"] is True and capability["vision"] is True
    assert capability["model_id"] == "vision-model"
    assert capability["max_images"] == agent.MAX_IMAGES_PER_MESSAGE
    assert "image/png" in capability["image_types"]

    async def text_model(manager):
        return {"id": "text-model", "modalities": {"vision": False}}

    monkeypatch.setattr(launcher_app, "_serve_model", text_model)
    capability = client.get("/api/chat/capabilities").json()
    assert capability["ok"] is True and capability["vision"] is False
    assert "--vision" in capability["reason"]


def test_chat_send_saves_serves_and_clears_uploaded_images(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient
    from tools.launcher import launcher as launcher_app

    store = config.Store(home=tmp_path)
    app = launcher_app.build_app(store, 8199)
    app.state.manager.state = "ready"

    async def vision_model(manager):
        return {"id": "vision-model", "modalities": {"vision": True}}

    monkeypatch.setattr(launcher_app, "_serve_model", vision_model)
    seen: dict = {}

    async def fake_run_agent(history, content, **kwargs):
        seen.update(kwargs)
        history.append({"role": "user", "content": content, "images": kwargs["images"]})
        return history.append({"role": "assistant", "content": "ok"})

    monkeypatch.setattr(launcher_app.agent, "run_agent", fake_run_agent)
    client = TestClient(app)
    result = client.post("/api/chat/send", json={
        "content": "看图",
        "images": [{"name": "shot.png", "data_url": image_data_url()}],
    })
    assert result.status_code == 200, result.text
    events = [json.loads(line[5:]) for line in result.text.splitlines() if line.startswith("data:")]
    assert events[-1]["type"] == "done"
    assert seen["images"][0]["mime"] == "image/png" and seen["include_images"] is True
    assert seen["max_tokens"] == 8192
    image = events[-1]["messages"][0]["images"][0]
    assert image["name"] == "shot.png"
    response = client.get(f"/api/chat/images/{image['id']}")
    assert response.status_code == 200
    assert response.content == PNG_BYTES and response.headers["content-type"].startswith("image/png")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert client.get("/api/chat/images/not-an-image-id").status_code == 404
    path = tmp_path / "chat" / "images" / f"{image['id']}.png"
    assert path.is_file()
    assert client.post("/api/chat/clear").status_code == 200
    assert not path.exists()


def test_chat_send_rejects_images_when_vision_is_disabled(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient
    from tools.launcher import launcher as launcher_app

    store = config.Store(home=tmp_path)
    app = launcher_app.build_app(store, 8199)
    app.state.manager.state = "ready"

    async def text_model(manager):
        return {"id": "text-model", "modalities": {"vision": False}}

    monkeypatch.setattr(launcher_app, "_serve_model", text_model)
    client = TestClient(app)
    result = client.post("/api/chat/send", json={
        "content": "看图", "images": [{"name": "shot.png", "data_url": image_data_url()}],
    })
    assert result.status_code == 400
    assert "--vision" in result.json()["detail"]["errors"][0]
    assert not (tmp_path / "chat" / "images").exists()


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


def test_run_agent_emits_round_and_stream_events(tmp_path: Path) -> None:
    history = agent.ChatHistory(tmp_path)
    events: list[dict] = []

    async def streaming_answer(emit):
        await emit({"type": "reasoning", "delta": "想"})
        await emit({"type": "content", "delta": "你好"})
        return response_with_text("你好", reasoning="想")

    fake = FakeChat([
        response_with_tool("launcher_status", {}),
        streaming_answer,
    ])

    async def sink(event):
        events.append(event)

    async def scenario():
        return await agent.run_agent(
            history, "hi", chat=fake, ctx=agent.ToolContext(), on_event=sink)

    message = asyncio.run(scenario())
    types = [event["type"] for event in events]
    assert types.count("round") == 2
    assert "tool_call" in types and "tool_result" in types
    assert "reasoning" in types and "content" in types
    assert events[-1] == {"type": "content", "delta": "你好"}
    assert message["content"] == "你好"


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
        sink = kwargs.get("on_event")
        if sink is not None:
            await sink({"type": "content", "delta": "reply:"})
        history.append({"role": "user", "content": content})
        return history.append({"role": "assistant", "content": "reply:" + content})

    monkeypatch.setattr(launcher_app.agent, "run_agent", fake_run_agent)
    client = TestClient(app)
    assert client.get("/api/chat/history").json()["messages"] == []
    result = client.post("/api/chat/send", json={"content": "hi"})
    assert result.status_code == 200, result.text
    events = [json.loads(line[5:]) for line in result.text.splitlines() if line.startswith("data:")]
    assert events[-1]["type"] == "done"
    assert [event["type"] for event in events] == ["content", "done"]
    payload = events[-1]
    assert [m["content"] for m in payload["messages"]] == ["hi", "reply:hi"]
    assert payload["message"]["content"] == "reply:hi"
    assert [m["content"] for m in client.get("/api/chat/history").json()["messages"]] == ["hi", "reply:hi"]
    assert agent.ChatHistory(tmp_path).messages[-1]["content"] == "reply:hi"
    assert client.post("/api/chat/clear").json()["messages"] == []
    assert client.post("/api/chat/send", json={"content": "  "}).status_code == 400


def test_chat_send_reassembles_streamed_tool_calls(tmp_path: Path, monkeypatch) -> None:
    """The SSE deltas rebuilt into tool_calls must be accepted on the following request round."""

    import httpx
    from fastapi.testclient import TestClient
    from tools.launcher import launcher as launcher_app

    store = config.Store(home=tmp_path)
    app = launcher_app.build_app(store, 8199)
    app.state.manager.state = "ready"
    requests: list[dict] = []

    class FakeResponse:
        def __init__(self, *, lines=None, payload=None) -> None:
            self.status_code = 200
            self._lines = lines or []
            self._payload = payload

        async def aread(self) -> bytes:
            return b""

        async def aiter_lines(self):
            for line in self._lines:
                yield line

        def json(self):
            return self._payload

    rounds = [
        [
            'data: {"choices":[{"delta":{"role":"assistant","tool_calls":[{"index":0,'
            '"id":"call_abc","function":{"name":"launcher_status","arguments":"{}"}}]}}]}',
            "data: [DONE]",
        ],
        [
            'data: {"choices":[{"delta":{"reasoning_content":"thinking "}}]}',
            'data: {"choices":[{"delta":{"content":"final "}}]}',
            'data: {"choices":[{"delta":{"content":"answer"}}],"timings":{"prompt_per_second":12.5}}',
            "data: [DONE]",
        ],
    ]

    class FakeStream:
        def __init__(self, response: FakeResponse) -> None:
            self.response = response

        async def __aenter__(self) -> FakeResponse:
            return self.response

        async def __aexit__(self, *exc) -> bool:
            return False

    class FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc) -> bool:
            return False

        async def get(self, url: str) -> FakeResponse:
            return FakeResponse(payload={"data": [{"id": "test-model"}]})

        def stream(self, method: str, url: str, json=None) -> FakeStream:
            requests.append(json)
            return FakeStream(FakeResponse(lines=rounds[len(requests) - 1]))

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    client = TestClient(app)
    result = client.post("/api/chat/send", json={"content": "状态？", "tools": True})
    assert result.status_code == 200, result.text
    events = [json.loads(line[5:]) for line in result.text.splitlines() if line.startswith("data:")]
    types = [event["type"] for event in events]
    assert "tool_call" in types and "tool_result" in types
    assert types[-2:] == ["content", "done"]
    assert [event["type"] for event in events if event["type"] in ("reasoning", "content")] == [
        "reasoning", "content", "content"]

    first, second = requests
    assert first["stream"] is True and first["tools"] and first["max_tokens"] == 8192
    call = [m for m in second["messages"] if m.get("tool_calls")][0]["tool_calls"][0]
    assert call["type"] == "function" and call["id"] == "call_abc"
    assert [m["role"] for m in second["messages"]] == ["system", "user", "assistant", "tool"]
    assert second["messages"][3]["tool_call_id"] == "call_abc"
    done = events[-1]
    assert done["message"]["content"] == "final answer"
    assert done["message"]["reasoning"] == "thinking "
    assert done["message"]["steps"][0]["tool"] == "launcher_status"
    assert done["message"]["timings"]["prompt_per_second"] == 12.5
