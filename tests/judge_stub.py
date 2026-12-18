"""A fake OpenAI-compatible endpoint: replies are scripted, requests are recorded."""

import json

import httpx

from agent_tracer.evals import Judge


class FakeEndpoint:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, httpx.Response):
            return reply
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini-2024-07-18",
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            },
        )

    def body(self, index):
        return json.loads(self.requests[index].content)

    def judge(self, **kwargs):
        self.waits = []
        client = httpx.Client(transport=httpx.MockTransport(self))
        return Judge("gpt-4o-mini", client=client, sleep=self.waits.append, **kwargs)


def verdict(verdict, quote="", reason="because"):
    return {"quote": quote, "reason": reason, "verdict": verdict}


def relevance(*answered):
    return {"parts": [{"asked": f"part {i}", "reason": "r", "answered": a} for i, a in enumerate(answered)]}
