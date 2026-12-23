import hashlib
import json
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Final

import httpx
import pytest
import yaml
from aiohttp import web
from aiohttp.test_utils import TestServer

import litellm
from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER

_NAME: Final = "Ada Quill"
_NAME_PATTERN: Final = re.compile(re.escape(_NAME))
_ORG_PATTERN: Final = re.compile(r"BLUEPEAK HOLDINGS INC\.|Bluepeak Holdings Inc\.|Bluepeak")
_MASTER_KEY: Final = "sk-presidio-http-test"
_PNG: Final = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


def _detector_app(scanned: list[str]) -> web.Application:
    async def analyze(request: web.Request) -> web.Response:
        text: Final = (await request.json()).get("text") or ""
        scanned.append(text)
        return web.json_response(
            [
                {"entity_type": entity_type, "start": m.start(), "end": m.end(), "score": 0.9}
                for pattern, entity_type in ((_NAME_PATTERN, "PERSON"), (_ORG_PATTERN, "ORGANIZATION"))
                for m in pattern.finditer(text)
            ]
        )

    async def anonymize(request: web.Request) -> web.Response:
        body: Final = await request.json()
        return web.json_response({"text": _NAME_PATTERN.sub("<PERSON>", body["text"]), "items": []})

    app: Final = web.Application()
    app.router.add_post("/analyze", analyze)
    app.router.add_post("/anonymize", anonymize)
    return app


class _Provider:
    """A fake OpenAI-compatible upstream that records every body it receives and echoes the last user text."""

    def __init__(self) -> None:
        self.bodies: Final[list[tuple[str, str]]] = []
        self.scanned: Final[list[str]] = []

    def app(self) -> web.Application:
        async def any_route(request: web.Request) -> web.StreamResponse:
            raw: Final = await request.text()
            self.bodies.append((request.path, raw))
            body: Final = json.loads(raw or "{}")
            if request.path.endswith("/embeddings"):
                return web.json_response(
                    {
                        "object": "list",
                        "model": "fake",
                        "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}],
                    }
                )
            last: Final = body.get("messages", [{}])[-1].get("content")
            echo: Final = last if isinstance(last, str) else "ok"
            if body.get("stream"):
                stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await stream.prepare(request)
                pieces = ((echo[: len(echo) // 2], None), (echo[len(echo) // 2 :], None), ("", "stop"))
                for piece, finish in pieces:
                    chunk = {
                        "id": "c1",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": "fake",
                        "choices": [
                            {"index": 0, "delta": {"role": "assistant", "content": piece}, "finish_reason": finish}
                        ],
                    }
                    await stream.write(f"data: {json.dumps(chunk)}\n\n".encode())
                await stream.write(b"data: [DONE]\n\n")
                await stream.write_eof()
                return stream
            return web.json_response(
                {
                    "id": "c1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "fake",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": echo}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
            )

        app: Final = web.Application()
        app.router.add_route("POST", "/{tail:.*}", any_route)
        return app

    def saw_the_name(self) -> bool:
        return any(_NAME in raw for _, raw in self.bodies)


@asynccontextmanager
async def _proxy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[tuple[httpx.AsyncClient, _Provider]]:
    from litellm.proxy.proxy_server import app, cleanup_router_config_variables, initialize

    provider: Final = _Provider()
    async with TestServer(_detector_app(provider.scanned)) as detector, TestServer(provider.app()) as upstream:
        base: Final = str(upstream.make_url("/v1"))
        config: Final = {
            "model_list": [
                {
                    "model_name": "fake-chat",
                    "litellm_params": {"model": "openai/fake", "api_base": base, "api_key": "sk-x"},
                },
                {
                    "model_name": "fake-embed",
                    "litellm_params": {"model": "openai/fake-embed", "api_base": base, "api_key": "sk-x"},
                },
            ],
            "general_settings": {"master_key": _MASTER_KEY},
            "guardrails": [
                {
                    "guardrail_name": "client-pii",
                    "litellm_params": {
                        "guardrail": "presidio",
                        "mode": "pre_call",
                        "default_on": False,
                        "output_parse_pii": True,
                        "presidio_filter_scope": "input",
                        "presidio_analyzer_api_base": str(detector.make_url("/")),
                        "presidio_anonymizer_api_base": str(detector.make_url("/")),
                        "pii_entities_config": {"PERSON": "MASK", "ORGANIZATION": "MASK"},
                    },
                }
            ],
        }
        config_path: Final = tmp_path / "config.yaml"
        config_path.write_text(yaml.safe_dump(config))
        monkeypatch.setenv("LITELLM_DANGEROUSLY_PERMIT_WEAK_OR_UNSET_MASTER_KEY", "true")
        monkeypatch.setenv("PRESIDIO_TOKEN_SECRET", "test-secret")
        cleanup_router_config_variables()
        await initialize(config=str(config_path))
        transport: Final = httpx.ASGITransport(app=app)
        try:
            async with httpx.AsyncClient(
                transport=transport, base_url="http://proxy", headers={"Authorization": f"Bearer {_MASTER_KEY}"}
            ) as client:
                yield client, provider
        finally:
            IN_MEMORY_GUARDRAIL_HANDLER.IN_MEMORY_GUARDRAILS.clear()
            IN_MEMORY_GUARDRAIL_HANDLER.guardrail_id_to_custom_guardrail.clear()
            litellm.callbacks.clear()


def _chat(messages: list[dict[str, object]], **extra: object) -> dict[str, object]:
    return {"model": "fake-chat", "messages": messages, "guardrails": ["client-pii"], **extra}


async def test_a_masked_chat_reaches_the_provider_tokenised_and_returns_restored(tmp_path, monkeypatch) -> None:
    """Positive control: the proxy path masks the name on the way out and restores it on the way back."""
    async with _proxy(tmp_path, monkeypatch) as (client, provider):
        reply = await client.post("/v1/chat/completions", json=_chat([{"role": "user", "content": f"Hi {_NAME}"}]))

    assert reply.status_code == 200, reply.text
    assert provider.bodies and not provider.saw_the_name()
    assert reply.json()["choices"][0]["message"]["content"] == f"Hi {_NAME}"


async def test_a_streamed_masked_chat_is_restored(tmp_path, monkeypatch) -> None:
    """Streaming replies must still be unmasked when the guardrail runs on its native hooks."""
    async with _proxy(tmp_path, monkeypatch) as (client, provider):
        reply = await client.post(
            "/v1/chat/completions", json=_chat([{"role": "user", "content": f"Hi {_NAME}"}], stream=True)
        )

    assert reply.status_code == 200, reply.text
    assert provider.bodies and not provider.saw_the_name()
    text = "".join(
        (json.loads(line[6:])["choices"][0]["delta"].get("content") or "")
        for line in reply.text.splitlines()
        if line.startswith("data: {")
    )
    assert text == f"Hi {_NAME}"


async def test_short_and_upper_case_forms_of_a_company_reach_the_provider_linked(tmp_path, monkeypatch) -> None:
    """Fina summed one company as two when its full and short names got unrelated tokens."""
    question: Final = (
        "BLUEPEAK HOLDINGS INC. | 40\nBluepeak Holdings Inc. paid 40 and Bluepeak paid 60. Total for Bluepeak?"
    )
    async with _proxy(tmp_path, monkeypatch) as (client, provider):
        reply = await client.post("/v1/chat/completions", json=_chat([{"role": "user", "content": question}]))

    assert reply.status_code == 200, reply.text
    sent: Final = json.loads(provider.bodies[-1][1])["messages"][-1]["content"]
    assert "bluepeak" not in sent.casefold()
    word: Final = re.search(r"<ORGANIZATION_([0-9a-f]{6})> Holdings Inc\. paid 40", sent)
    assert word is not None, sent
    assert sent == (
        f"<ORGANIZATION_UPPER_{word[1]}> HOLDINGS INC. | 40\n<ORGANIZATION_{word[1]}> Holdings Inc. paid 40 and "
        f"<ORGANIZATION_{word[1]}> paid 60. Total for <ORGANIZATION_{word[1]}>?"
    )
    assert reply.json()["choices"][0]["message"]["content"] == question


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


async def test_vouched_public_text_is_not_scanned_but_still_hides_the_chats_names(tmp_path, monkeypatch) -> None:
    """Scanning Finrep's own handbooks cost minutes; a filing must still not reveal who a token stands for."""
    filing: Final = "Annual report of Bluepeak. Registrant: Bluepeak. Auditor: Ada Quill."
    messages: Final = [
        {"role": "user", "content": "Summarise the filing for Bluepeak"},
        {"role": "assistant", "content": None, "tool_calls": [_tool_call("call_1", "{}")]},
        {"role": "tool", "tool_call_id": "call_1", "content": filing},
    ]
    async with _proxy(tmp_path, monkeypatch) as (client, provider):
        reply = await client.post(
            "/v1/chat/completions", json=_chat(messages, metadata={"pii_public_text": [_digest(filing)]})
        )

    assert reply.status_code == 200, reply.text
    assert filing not in provider.scanned
    sent: Final = json.loads(provider.bodies[-1][1])["messages"]
    assert "bluepeak" not in json.dumps(sent).casefold()
    # A name found only in public text identifies nobody in the chat, so it stays readable.
    assert _NAME in sent[2]["content"]
    assert reply.json()["choices"][0]["message"]["content"] == filing


@pytest.mark.parametrize(
    ("role", "vouched"),
    [
        pytest.param("user", f"Notes by {_NAME}", id="text-changed-since-it-was-vouched-for"),
        pytest.param("system", f"Notes by {_NAME}.", id="system-prompt-carries-org-details"),
        pytest.param("assistant", f"Notes by {_NAME}.", id="reply-quotes-the-user"),
    ],
)
async def test_text_that_is_not_exactly_vouched_public_text_is_scanned(tmp_path, monkeypatch, role, vouched) -> None:
    """A wrong or stale digest must cost a scan, never a leak."""
    messages: Final = [{"role": role, "content": f"Notes by {_NAME}."}, {"role": "user", "content": "Go on"}]
    async with _proxy(tmp_path, monkeypatch) as (client, provider):
        reply = await client.post(
            "/v1/chat/completions", json=_chat(messages, metadata={"pii_public_text": [_digest(vouched)]})
        )

    assert reply.status_code == 200, reply.text
    assert provider.bodies and not provider.saw_the_name()


def _tool_call(call_id: str, arguments: str) -> dict[str, object]:
    return {"id": call_id, "type": "function", "function": {"name": "lookup", "arguments": arguments}}


@pytest.mark.parametrize(
    "content",
    [
        [{"type": "image_url", "image_url": {"url": _PNG}}],
        [{"type": "text", "text": f"Who is {_NAME}?"}, {"type": "image_url", "image_url": {"url": _PNG}}],
    ],
    ids=["image-only", "text-and-image"],
)
async def test_an_image_request_is_refused_before_the_provider(tmp_path, monkeypatch, content) -> None:
    """An image cannot be masked, so a masked request carrying one must never reach the provider."""
    async with _proxy(tmp_path, monkeypatch) as (client, provider):
        reply = await client.post("/v1/chat/completions", json=_chat([{"role": "user", "content": content}]))

    assert reply.status_code == 400, reply.text
    assert provider.bodies == []


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/responses", {"model": "fake-chat", "input": f"Hi {_NAME}"}),
        ("/v1/embeddings", {"model": "fake-embed", "input": f"Hi {_NAME}"}),
    ],
    ids=["responses", "embeddings"],
)
async def test_a_non_chat_request_is_refused_before_the_provider(tmp_path, monkeypatch, path, body) -> None:
    """The guardrail masks chat messages only, so other endpoints must not pass it unmasked."""
    async with _proxy(tmp_path, monkeypatch) as (client, provider):
        reply = await client.post(path, json={**body, "guardrails": ["client-pii"]})

    assert reply.status_code == 400, reply.text
    assert provider.bodies == []


async def test_legacy_function_call_arguments_are_masked(tmp_path, monkeypatch) -> None:
    """A name inside a legacy assistant function_call must be tokenised before the provider sees it."""
    messages: Final = [
        {"role": "user", "content": "Look someone up"},
        {
            "role": "assistant",
            "content": None,
            "function_call": {"name": "lookup", "arguments": json.dumps({"who": _NAME})},
        },
        {"role": "function", "name": "lookup", "content": "found"},
    ]
    async with _proxy(tmp_path, monkeypatch) as (client, provider):
        reply = await client.post("/v1/chat/completions", json=_chat(messages))

    assert reply.status_code == 200, reply.text
    assert provider.bodies and not provider.saw_the_name()


async def test_tool_call_arguments_in_history_are_masked(tmp_path, monkeypatch) -> None:
    """Modern assistant tool_calls must stay masked now that masking runs on the native pre-call hook."""
    messages: Final = [
        {"role": "user", "content": "Look someone up"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "t1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": json.dumps({"who": _NAME})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "t1", "content": f"{_NAME} is a director"},
    ]
    async with _proxy(tmp_path, monkeypatch) as (client, provider):
        reply = await client.post("/v1/chat/completions", json=_chat(messages))

    assert reply.status_code == 200, reply.text
    assert provider.bodies and not provider.saw_the_name()


@pytest.mark.parametrize(
    "system",
    [f"You are helping {_NAME}.", [{"type": "text", "text": f"You are helping {_NAME}."}]],
    ids=["system-string", "system-blocks"],
)
async def test_an_anthropic_messages_request_is_refused_before_the_provider(tmp_path, monkeypatch, system) -> None:
    """The guardrail masks Chat Completions only, so /v1/messages must not pass with its system prompt unmasked."""
    body: Final = {
        "model": "fake-chat",
        "max_tokens": 16,
        "system": system,
        "messages": [{"role": "user", "content": "Hello"}],
        "guardrails": ["client-pii"],
    }
    async with _proxy(tmp_path, monkeypatch) as (client, provider):
        reply = await client.post("/v1/messages", json=body)

    assert reply.status_code == 400, reply.text
    assert provider.bodies == []
