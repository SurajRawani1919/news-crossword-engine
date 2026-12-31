import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import BaseModel

from app.llm.llm_client import MAX_PARALLEL, BaseClient, LLMError


class Reply(BaseModel):
    ok: bool


class Fake(BaseClient):
    def __init__(self, replies=None):
        super().__init__()
        self.replies, self.active, self.peak, self.guard = replies, 0, 0, threading.Lock()

    def _complete(self, system, prompt, model, effort):
        with self.guard:
            self.active += 1
            self.peak = max(self.peak, self.active)
        threading.Event().wait(0.01)
        with self.guard:
            self.active -= 1
        reply = self.replies.pop(0) if self.replies else '{"ok": true}'
        if isinstance(reply, Exception):
            raise reply
        return reply, 0.5


def test_parallel_requests_are_capped():
    client = Fake()
    with ThreadPoolExecutor(30) as pool:
        list(pool.map(lambda _: client.ask("", "", Reply, "m", "low"), range(40)))
    assert client.peak <= MAX_PARALLEL and client.calls == 40 and client.cost_usd == 20


def test_bad_replies_are_retried_then_reported():
    assert Fake(["not json", LLMError("busy"), '{"ok": true}']).ask("", "", Reply, "m", "low").ok
    with pytest.raises(LLMError):
        Fake([LLMError("down")] * 9).ask("", "", Reply, "m", "low")
