"""One interface over two real providers: the Claude CLI and the Anthropic API.

Every call is stateless. Nothing is carried from one call to the next, which is what
gives the player no memory between puzzles.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Protocol, TypeVar

from pydantic import BaseModel

from app.config import load_settings
from app.llm.response_parser import LLMResponseError, parse_json
from app.utils.logger import get_logger
from app.utils.retry import with_retry

M = TypeVar("M", bound=BaseModel)
log = get_logger(__name__)


class LLMError(RuntimeError):
    """The provider failed to return a usable reply."""


class LLM(Protocol):
    def ask(self, system: str, prompt: str, schema: type[M], model: str, effort: str) -> M: ...


MAX_PARALLEL = 9  # requests in flight across all threads; each CLI request is its own process


class BaseClient:
    def __init__(self) -> None:
        cfg = load_settings()["llm"]
        self.timeout: int = cfg["timeout_seconds"]
        self.attempts: int = cfg["max_attempts"]
        self.calls = 0
        self.cost_usd = 0.0
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(MAX_PARALLEL)

    def ask(self, system: str, prompt: str, schema: type[M], model: str, effort: str) -> M:
        """Send one stateless request and return the validated JSON reply."""
        def once() -> M:
            with self._slots:
                text, cost = self._complete(system, prompt, model, effort)
            with self._lock:
                self.calls += 1
                self.cost_usd += cost
            return parse_json(text, schema)

        return with_retry(once, self.attempts, (LLMError, LLMResponseError), what=f"LLM {schema.__name__}")

    def _complete(self, system: str, prompt: str, model: str, effort: str) -> tuple[str, float]:
        raise NotImplementedError


class ClaudeCLIClient(BaseClient):
    """Headless `claude -p` with tools, settings, MCP and sessions all switched off."""

    def __init__(self) -> None:
        super().__init__()
        executable = shutil.which("claude")
        if not executable:
            raise LLMError("Claude CLI not found. Install it, or set LLM_PROVIDER=anthropic_api and LLM_API_KEY.")
        self.executable = executable
        # An empty working directory: no project files or CLAUDE.md can leak into a prompt.
        self.workdir = tempfile.mkdtemp(prefix="crossword-llm-")

    def _complete(self, system: str, prompt: str, model: str, effort: str) -> tuple[str, float]:
        handle, name = tempfile.mkstemp(suffix=".txt")
        system_file = Path(name)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(system)
            done = subprocess.run(
                [self.executable, "-p", "--model", model, "--effort", effort, "--output-format", "json",
                 "--system-prompt-file", str(system_file), "--tools", "", "--setting-sources", "",
                 "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"],
                input=prompt, capture_output=True, text=True, encoding="utf-8",
                timeout=self.timeout, cwd=self.workdir,
            )
        except subprocess.TimeoutExpired as error:
            raise LLMError(f"Claude CLI timed out after {self.timeout}s") from error
        finally:
            system_file.unlink(missing_ok=True)
        try:
            reply = json.loads(done.stdout)
        except json.JSONDecodeError as error:
            raise LLMError(f"Claude CLI exit {done.returncode}: {(done.stderr or done.stdout)[:300]}") from error
        if reply.get("is_error"):
            raise LLMError(f"Claude CLI error: {str(reply.get('result'))[:300]}")
        return reply.get("result") or "", float(reply.get("total_cost_usd") or 0)


class AnthropicAPIClient(BaseClient):
    """Anthropic Messages API through the official SDK."""

    def __init__(self) -> None:
        super().__init__()
        import anthropic

        self._sdk = anthropic
        key = os.getenv("LLM_API_KEY") or None  # None lets the SDK resolve its own credentials
        self.client = anthropic.Anthropic(api_key=key, timeout=self.timeout)

    def _complete(self, system: str, prompt: str, model: str, effort: str) -> tuple[str, float]:
        try:
            with self.client.messages.stream(
                model=model, max_tokens=32000,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                output_config={"effort": effort},
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                message = stream.get_final_message()
        except (self._sdk.RateLimitError, self._sdk.InternalServerError, self._sdk.APIConnectionError) as error:
            raise LLMError(f"Anthropic API: {error}") from error
        if message.stop_reason != "end_turn":
            raise LLMError(f"Anthropic API stopped early: {message.stop_reason}")
        return "".join(b.text for b in message.content if b.type == "text"), 0.0


def create_client() -> BaseClient:
    provider = load_settings()["llm"]["provider"]
    clients = {"claude_cli": ClaudeCLIClient, "anthropic_api": AnthropicAPIClient}
    if provider not in clients:
        raise LLMError(f"Unknown LLM_PROVIDER {provider!r}; use one of {sorted(clients)}")
    return clients[provider]()
