"""Busy gateway dispatch for plugin-registered slash commands."""
from __future__ import annotations

import asyncio
import threading
from contextlib import contextmanager
from contextvars import copy_context
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run_busy import GatewayBusySessionMixin
from gateway.run_inbound import GatewayInboundMixin
from gateway.session import SessionSource, build_session_key
from gateway.session_context import clear_session_vars, get_session_env, set_session_vars


class _Config:
    group_sessions_per_user = True
    thread_sessions_per_user = False

    @staticmethod
    def get_connected_platforms():
        return []

    @staticmethod
    def get_home_channel(_platform):
        return None


class _Store:
    def __init__(self) -> None:
        self.entries = {}

    def add(self, session_key: str, session_id: str):
        now = datetime.now(UTC)
        entry = SimpleNamespace(
            session_key=session_key,
            session_id=session_id,
            created_at=now,
            updated_at=now,
        )
        self.entries[session_key] = entry
        return entry

    def lookup_by_session_key(self, session_key: str):
        return self.entries.get(session_key)


class _Adapter(BasePlatformAdapter):
    def __init__(self) -> None:
        super().__init__(PlatformConfig(enabled=True, token=""), Platform.TELEGRAM)
        self.sent: list[str] = []

    async def connect(self, *, is_reconnect: bool = False):
        pass

    async def disconnect(self):
        pass

    async def send(self, _chat_id, text, **_kwargs):
        self.sent.append(text)

    async def get_chat_info(self, _chat_id):
        return {}


class _Runner(GatewayBusySessionMixin, GatewayInboundMixin):
    def __init__(self, *, denied: str | None = None, draining: bool = False) -> None:
        self._denied = denied
        self._draining = draining
        self.config = _Config()
        self.session_store = _Store()
        self.slash_access_checked_with: list[str] = []
        self.adapter = None

    def _check_slash_access(self, _source, command):
        self.slash_access_checked_with.append(command)
        return self._denied

    @staticmethod
    def _status_action_gerund():
        return "stopping"

    @staticmethod
    def _is_user_authorized_for_source(_source):
        return True

    @staticmethod
    def _admit_bot_message_for_source(_source):
        return True

    @staticmethod
    def _effective_busy_input_mode(_source):
        return "steer"

    @staticmethod
    def _effective_busy_text_mode(_source):
        return "interrupt"

    @staticmethod
    async def _route_plaintext_approval_while_busy(_event, _session_key):
        return False

    @staticmethod
    def _peek_session_state(_session_key):
        return None

    @staticmethod
    async def _resolve_busy_steer_or_redirect(*_args):
        raise AssertionError("plugin command reached busy steer/interrupt resolution")

    def _delivery_adapter_for(self, _source):
        return self.adapter

    @staticmethod
    def _thread_metadata_for_source(_source):
        return {}

    @staticmethod
    def _session_key_for_source(_source):
        return "rederived-key-must-not-win"

    @contextmanager
    def _session_env_scope(self, context):
        tokens = set_session_vars(
            platform=context.source.platform.value,
            chat_id=context.source.chat_id,
            thread_id=context.source.thread_id or "",
            session_key=context.session_key,
            session_id=context.session_id,
        )
        try:
            yield
        finally:
            clear_session_vars(tokens)

    async def _run_in_executor_with_context(self, func, *args):
        loop = asyncio.get_running_loop()
        ctx = copy_context()
        return await loop.run_in_executor(None, ctx.run, func, *args)


def _source(chat_id: str = "chat-A") -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        chat_id=chat_id,
        user_id=f"user-{chat_id}",
        thread_id=f"thread-{chat_id}",
    )


def _event(command: str, args: str = ""):
    return SimpleNamespace(
        get_command=lambda: command,
        get_command_args=lambda: args,
        message_type=MessageType.TEXT,
    )


@pytest.fixture
def plugin_commands(monkeypatch):
    from hermes_cli import plugins

    entries: dict[str, dict] = {}
    monkeypatch.setattr(plugins, "get_plugin_commands", lambda: entries)
    return entries


@pytest.mark.asyncio
async def test_unknown_plugin_command_falls_through(plugin_commands):
    handled, result = await _Runner()._hm_busy_slash_or_photo(
        _event("not-a-plugin"), _source(), "admitted-key"
    )

    assert (handled, result) == (False, None)


@pytest.mark.asyncio
async def test_busy_plugin_command_defaults_to_reject(plugin_commands):
    called = False

    def handler(_args):
        nonlocal called
        called = True
        return "ran"

    plugin_commands["legacy"] = {"handler": handler}
    runner = _Runner()

    handled, result = await runner._hm_busy_slash_or_photo(
        _event("legacy"), _source(), "admitted-key"
    )

    assert handled is True
    assert "legacy" in result
    assert called is False
    assert runner.slash_access_checked_with == ["legacy"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("busy_policy", "expected_reply", "handler_called"),
    [(None, "can't run mid-turn", False), ("dispatch", "started", True)],
)
async def test_plugin_command_is_consumed_before_adapter_queue_or_steer(
    plugin_commands, busy_policy, expected_reply, handler_called
):
    called = False

    def handler(_args):
        nonlocal called
        called = True
        return "started"

    plugin_commands["clone"] = {"handler": handler}
    if busy_policy is not None:
        plugin_commands["clone"]["busy_policy"] = busy_policy
    runner = _Runner()
    adapter = runner.adapter = _Adapter()

    async def unexpected_idle_dispatch(_event):
        raise AssertionError("busy plugin command reached the idle message handler")

    adapter.set_message_handler(unexpected_idle_dispatch)
    adapter.set_busy_session_handler(runner._handle_active_session_busy_message)
    source = _source()
    session_key = build_session_key(source)
    runner.session_store.add(session_key, "session-id")
    adapter._active_sessions[session_key] = asyncio.Event()
    event = MessageEvent(
        text="/clone one.example two.example",
        message_type=MessageType.TEXT,
        source=source,
    )

    await adapter.handle_message(event)

    assert len(adapter.sent) == 1
    assert expected_reply in adapter.sent[0]
    assert handler_called is called
    assert session_key not in adapter._pending_messages


@pytest.mark.asyncio
async def test_explicit_busy_dispatch_uses_exact_admitted_session_context_off_loop(
    plugin_commands,
):
    loop_thread = threading.get_ident()
    seen = {}

    def handler(raw_args):
        seen.update(
            args=raw_args,
            thread=threading.get_ident(),
            chat_id=get_session_env("HERMES_SESSION_CHAT_ID"),
            thread_id=get_session_env("HERMES_SESSION_THREAD_ID"),
            session_key=get_session_env("HERMES_SESSION_KEY"),
            session_id=get_session_env("HERMES_SESSION_ID"),
        )
        return "started"

    plugin_commands["clone"] = {"handler": handler, "busy_policy": "dispatch"}
    runner = _Runner()
    runner.session_store.add("admitted-key", "admitted-session-id")

    handled, result = await runner._hm_busy_slash_or_photo(
        _event("clone", "one.example two.example"), _source(), "admitted-key"
    )

    assert (handled, result) == (True, "started")
    assert seen == {
        "args": "one.example two.example",
        "thread": seen["thread"],
        "chat_id": "chat-A",
        "thread_id": "thread-chat-A",
        "session_key": "admitted-key",
        "session_id": "admitted-session-id",
    }
    assert seen["thread"] != loop_thread
    assert get_session_env("HERMES_SESSION_KEY") == ""


@pytest.mark.asyncio
async def test_missing_session_entry_still_binds_exact_admitted_key(plugin_commands):
    seen = {}

    def handler(_raw_args):
        seen["session_key"] = get_session_env("HERMES_SESSION_KEY")
        seen["session_id"] = get_session_env("HERMES_SESSION_ID")
        return "ok"

    plugin_commands["fallback-key"] = {"handler": handler, "busy_policy": "dispatch"}
    runner = _Runner()

    handled, result = await runner._hm_busy_slash_or_photo(
        _event("fallback-key"), _source(), "admitted-key"
    )

    assert (handled, result) == (True, "ok")
    assert seen == {"session_key": "admitted-key", "session_id": ""}


@pytest.mark.asyncio
@pytest.mark.parametrize("returns_coroutine", [False, True])
async def test_busy_plugin_dispatch_awaits_async_results(plugin_commands, returns_coroutine):
    async def finish(raw_args):
        await asyncio.sleep(0)
        return f"done:{raw_args}"

    handler = (lambda raw_args: finish(raw_args)) if returns_coroutine else finish
    plugin_commands["await-me"] = {"handler": handler, "busy_policy": "dispatch"}
    runner = _Runner()
    runner.session_store.add("admitted-key", "session-id")

    handled, result = await runner._hm_busy_slash_or_photo(
        _event("await-me", "payload"), _source(), "admitted-key"
    )

    assert (handled, result) == (True, "done:payload")


@pytest.mark.asyncio
async def test_busy_plugin_context_is_isolated_across_concurrent_commands(plugin_commands):
    started = {"A": asyncio.Event(), "B": asyncio.Event()}
    seen = {}

    async def handler(raw_args):
        started[raw_args].set()
        await started["B" if raw_args == "A" else "A"].wait()
        seen[raw_args] = (
            get_session_env("HERMES_SESSION_CHAT_ID"),
            get_session_env("HERMES_SESSION_KEY"),
            get_session_env("HERMES_SESSION_ID"),
        )
        return raw_args

    plugin_commands["isolate"] = {"handler": handler, "busy_policy": "dispatch"}
    runner = _Runner()
    runner.session_store.add("key-A", "session-A")
    runner.session_store.add("key-B", "session-B")

    results = await asyncio.gather(
        runner._hm_busy_slash_or_photo(_event("isolate", "A"), _source("A"), "key-A"),
        runner._hm_busy_slash_or_photo(_event("isolate", "B"), _source("B"), "key-B"),
    )

    assert results == [(True, "A"), (True, "B")]
    assert seen == {
        "A": ("A", "key-A", "session-A"),
        "B": ("B", "key-B", "session-B"),
    }


@pytest.mark.asyncio
async def test_busy_plugin_access_gate_precedes_handler(plugin_commands):
    called = False

    def handler(_args):
        nonlocal called
        called = True
        return "ran"

    plugin_commands["admin-only"] = {"handler": handler, "busy_policy": "dispatch"}
    runner = _Runner(denied="denied")

    handled, result = await runner._hm_busy_slash_or_photo(
        _event("admin-only"), _source(), "admitted-key"
    )

    assert (handled, result) == (True, "denied")
    assert called is False


@pytest.mark.asyncio
async def test_busy_plugin_drain_gate_precedes_handler(plugin_commands):
    called = False

    def handler(_args):
        nonlocal called
        called = True
        return "ran"

    plugin_commands["during-drain"] = {"handler": handler, "busy_policy": "dispatch"}
    runner = _Runner(draining=True)

    handled, result = await runner._hm_busy_slash_or_photo(
        _event("during-drain"), _source(), "admitted-key"
    )

    assert handled is True
    assert "not accepting new work" in result
    assert called is False


@pytest.mark.asyncio
async def test_silent_busy_plugin_handler_is_consumed(plugin_commands):
    plugin_commands["quiet"] = {
        "handler": lambda _args: None,
        "busy_policy": "dispatch",
    }
    runner = _Runner()
    runner.session_store.add("admitted-key", "session-id")

    handled, result = await runner._hm_busy_slash_or_photo(
        _event("quiet"), _source(), "admitted-key"
    )

    assert (handled, result) == (True, None)


@pytest.mark.asyncio
async def test_busy_plugin_handler_exception_is_safely_consumed(plugin_commands):
    def handler(_args):
        raise RuntimeError("boom")

    plugin_commands["boom"] = {"handler": handler, "busy_policy": "dispatch"}
    runner = _Runner()
    runner.session_store.add("admitted-key", "session-id")

    handled, result = await runner._hm_busy_slash_or_photo(
        _event("boom"), _source(), "admitted-key"
    )

    assert (handled, result) == (True, None)
    assert get_session_env("HERMES_SESSION_KEY") == ""


@pytest.mark.asyncio
async def test_busy_plugin_telegram_underscore_matches_hyphen(plugin_commands):
    plugin_commands["clone-status"] = {
        "handler": lambda _args: "ok",
        "busy_policy": "dispatch",
    }
    runner = _Runner()
    runner.session_store.add("admitted-key", "session-id")

    handled, result = await runner._hm_busy_slash_or_photo(
        _event("clone_status"), _source(), "admitted-key"
    )

    assert (handled, result) == (True, "ok")
