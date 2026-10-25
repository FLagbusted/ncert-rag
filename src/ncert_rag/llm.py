"""LLM providers behind one function: complete(system, user) -> str."""
from __future__ import annotations

import json
import os
import urllib.request


class EchoLLM:
    """Deterministic stand-in for tests: returns valid JSON built from the context ids."""

    def complete(self, system: str, user: str) -> str:
        if '"questions"' in system:
            ids = [l.split("]")[0].strip("[ ") for l in user.splitlines() if l.startswith("[")]
            n = int(user.split("COUNT=")[1].split()[0]) if "COUNT=" in user else 1
            qs = [{"question": f"Explain the idea discussed in source {i + 1} in your own words.",
                   "options": None, "answer": "Teacher to verify against the cited page.",
                   "citations": [ids[i % len(ids)]] if ids else []} for i in range(n)]
            return json.dumps({"questions": qs})
        ids = [l.split("]")[0].strip("[ ") for l in user.splitlines() if l.startswith("[")]
        return f"See the cited pages. [{ids[0]}]" if ids else "Not covered in the indexed books."


class AnthropicLLM:
    def __init__(self, model: str):
        import anthropic

        self.client, self.model = anthropic.Anthropic(), model

    def complete(self, system: str, user: str) -> str:
        msg = self.client.messages.create(
            model=self.model, max_tokens=4000, system=system,
            messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in msg.content if b.type == "text")


class OllamaLLM:
    """Local model for fully on-prem deployments (no text leaves the school)."""

    def __init__(self, url: str, model: str, num_ctx: int = 16384, temperature: float = 0.3,
                 think: bool = False):
        self.url, self.model, self.think = url.rstrip("/"), model, think
        # Ollama's default context is small and silently truncates long source lists
        self.options = {"num_ctx": num_ctx, "temperature": temperature}

    def complete(self, system: str, user: str) -> str:
        body = json.dumps({"model": self.model, "stream": False, "format": "json"
                           if '"questions"' in system else "", "options": self.options,
                           "think": self.think,  # hidden reasoning makes answers ~10x slower
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}]}).encode()
        req = urllib.request.Request(f"{self.url}/api/chat", body,
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["message"]["content"]


def get_llm(settings: dict):
    cfg = settings.get("llm", {})
    provider = os.environ.get("NCERT_RAG_LLM", cfg.get("provider", "echo"))
    if provider == "anthropic":
        return AnthropicLLM(cfg.get("anthropic_model", "claude-sonnet-5-5"))
    if provider == "ollama":
        return OllamaLLM(cfg.get("ollama_url", "http://localhost:11434"),
                         cfg.get("ollama_model", "gemma4:12b"), cfg.get("num_ctx", 16384),
                         cfg.get("temperature", 0.3), cfg.get("think", False))
    return EchoLLM()
