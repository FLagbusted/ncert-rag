"""LLM providers behind one function: complete(system, user[, images]) -> str.

`images` carries PNG bytes of the book's own figures, for the questions whose answer is
printed only inside the diagram ("Draw a labelled diagram of the human eye"). A provider
that cannot read images says so with `supports_images`, and is never sent any.
"""
from __future__ import annotations

import base64
import json
import os
import urllib.request


class EchoLLM:
    """Deterministic stand-in for tests: returns valid JSON built from the context ids."""

    supports_images = False

    def complete(self, system: str, user: str, images: list[bytes] | None = None) -> str:
        if '"questions"' in system:
            ids = [l.split("]")[0].strip("[ ") for l in user.splitlines() if l.startswith("[")]
            n = int(user.split("COUNT=")[1].split()[0]) if "COUNT=" in user else 1
            mcq = "TYPE=mcq" in user
            qs = [{"question": f"Explain the idea discussed in source {i + 1} in your own words.",
                   "options": [f"Option {c} for question {i + 1}" for c in "ABCD"] if mcq
                              else None,
                   "answer": "Teacher to verify against the cited page.",
                   "citations": [ids[i % len(ids)]] if ids else []} for i in range(n)]
            return json.dumps({"questions": qs})
        ids = [l.split("]")[0].strip("[ ") for l in user.splitlines() if l.startswith("[")]
        return f"See the cited pages. [{ids[0]}]" if ids else "Not covered in the indexed books."


class AnthropicLLM:
    supports_images = True

    def __init__(self, model: str):
        import anthropic

        self.client, self.model = anthropic.Anthropic(), model

    def complete(self, system: str, user: str, images: list[bytes] | None = None) -> str:
        content: list[dict] = [{"type": "image", "source": {
            "type": "base64", "media_type": "image/png",
            "data": base64.b64encode(png).decode()}} for png in images or []]
        content.append({"type": "text", "text": user})
        msg = self.client.messages.create(
            model=self.model, max_tokens=4000, system=system,
            messages=[{"role": "user", "content": content}])
        return "".join(b.text for b in msg.content if b.type == "text")


class OllamaLLM:
    """Local model for fully on-prem deployments (no text leaves the school)."""

    def __init__(self, url: str, model: str, num_ctx: int = 16384, temperature: float = 0.3,
                 think: bool = False, vision_options: dict | None = None,
                 timeout: int = 300, vision_timeout: int = 1200):
        self.url, self.model, self.think = url.rstrip("/"), model, think
        # A text answer takes ~12 s. Reading a figure on the CPU takes 233-294 s measured,
        # which a flat 300 s budget only just covers -- and did not cover on a loaded box:
        # a 218-question eval died on question 217 with a read timeout, discarding an hour.
        # So the two calls get separate budgets, and the slow one is generous.
        self.timeout, self.vision_timeout = timeout, vision_timeout
        # Ollama's default context is small and silently truncates long source lists
        self.options = {"num_ctx": num_ctx, "temperature": temperature}
        # The Jetson CUDA build cannot run the vision encoder on the GPU at all: clip_encode
        # dies in ggml_cuda_pool_vmm::alloc ("CUDA error: out of memory") with 58 GiB free
        # and for any image size, because Tegra's virtual memory management cannot serve the
        # pool. num_gpu=0 reads the figure on the CPU instead — ~150 s, paid only by a
        # question the text cannot answer — and keep_alive=0 drops that CPU copy afterwards
        # so the resident server keeps its GPU model warm.
        self.vision_options = {"num_gpu": 0} if vision_options is None else vision_options
        self._vision = None

    @property
    def supports_images(self) -> bool:
        """Ollama knows which of its models can see; asking it once beats a setting the
        school has to keep in step with the model it pulled."""
        if self._vision is None:
            self._vision = False
            try:
                req = urllib.request.Request(f"{self.url}/api/show",
                                             json.dumps({"model": self.model}).encode(),
                                             {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    caps = json.loads(r.read()).get("capabilities") or []
                self._vision = "vision" in caps
            except Exception:       # an older Ollama has no /api/show: assume text only
                pass
        return self._vision

    def complete(self, system: str, user: str, images: list[bytes] | None = None) -> str:
        message = {"role": "user", "content": user}
        options, request = self.options, {}
        if images:
            message["images"] = [base64.b64encode(png).decode() for png in images]
            options = {**self.options, **self.vision_options}
            request = {"keep_alive": 0}
        body = json.dumps({"model": self.model, "stream": False, "format": "json"
                           if '"questions"' in system else "", "options": options,
                           "think": self.think,  # hidden reasoning makes answers ~10x slower
                           "messages": [{"role": "system", "content": system},
                                        message], **request}).encode()
        req = urllib.request.Request(f"{self.url}/api/chat", body,
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(
                req, timeout=self.vision_timeout if images else self.timeout) as r:
            return json.loads(r.read())["message"]["content"]


def get_llm(settings: dict):
    cfg = settings.get("llm", {})
    provider = os.environ.get("NCERT_RAG_LLM", cfg.get("provider", "echo"))
    if provider == "anthropic":
        return AnthropicLLM(cfg.get("anthropic_model", "claude-sonnet-5-5"))
    if provider == "ollama":
        return OllamaLLM(cfg.get("ollama_url", "http://localhost:11434"),
                         os.environ.get("MODEL") or cfg.get("ollama_model", "gemma4:12b"),
                         cfg.get("num_ctx", 16384),
                         cfg.get("temperature", 0.3), cfg.get("think", False),
                         cfg.get("vision_options"), cfg.get("timeout_seconds", 300),
                         cfg.get("vision_timeout_seconds", 1200))
    return EchoLLM()
