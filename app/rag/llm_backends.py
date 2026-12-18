"""
llm_backends.py - pluggable open-source LLM backends. No proprietary API is used anywhere.

  OllamaBackend        local Ollama server           (ollama pull <model>; default http://localhost:11434)
  OpenAICompatBackend  any server speaking the OpenAI chat protocol: llama.cpp `llama-server`, vLLM,
                       LM Studio, text-generation-webui ...            (e.g. http://localhost:8080/v1)
  HFBackend            run a Hugging Face model in-process (needs transformers + torch)
  MockBackend          scripted responses for tests

All backends decode greedily (temperature 0) so the same evidence gives the same answer.
Only the standard library is needed for Ollama / OpenAI-compatible servers.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    """Backend unreachable, timed out, or returned something unusable."""


def _post(url: str, payload: dict, headers: dict | None = None, timeout: int = 180) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
        raise LLMError(f"{type(e).__name__}: {e}") from e


class LLMBackend:
    name = "base"

    def generate(self, system: str, user: str, *, temperature: float = 0.0, max_tokens: int = 350) -> str:
        raise NotImplementedError


class OllamaBackend(LLMBackend):
    def __init__(self, model: str = "llama3.1:8b", host: str = "http://localhost:11434", num_ctx: int = 4096):
        self.model, self.host, self.num_ctx, self.name = model, host.rstrip("/"), num_ctx, f"ollama:{model}"

    def generate(self, system, user, *, temperature=0.0, max_tokens=350):
        out = _post(f"{self.host}/api/chat", {
            "model": self.model, "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": temperature, "seed": 0, "num_predict": max_tokens,
                        "num_ctx": self.num_ctx}})
        try:
            return out["message"]["content"]
        except (KeyError, TypeError) as e:
            raise LLMError(f"unexpected Ollama response: {str(out)[:200]}") from e


class OpenAICompatBackend(LLMBackend):
    def __init__(self, model: str = "local", base_url: str = "http://localhost:8080/v1", api_key: str = "none"):
        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key
        self.name = f"openai-compat:{model}"

    def generate(self, system, user, *, temperature=0.0, max_tokens=350):
        out = _post(f"{self.base_url}/chat/completions", {
            "model": self.model, "temperature": temperature, "max_tokens": max_tokens, "seed": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            headers={"Authorization": f"Bearer {self.api_key}"})
        try:
            return out["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unexpected response: {str(out)[:200]}") from e


class HFBackend(LLMBackend):
    def __init__(self, model_id: str = "Qwen/Qwen2.5-7B-Instruct"):
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise LLMError("pip install transformers torch accelerate") from e
        self.name = f"hf:{model_id}"
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", torch_dtype="auto")

    def generate(self, system, user, *, temperature=0.0, max_tokens=350):
        prompt = self.tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)
        ids = self.tok(prompt, return_tensors="pt").to(self.model.device)
        out = self.model.generate(**ids, max_new_tokens=max_tokens, do_sample=False)
        return self.tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True)


class MockBackend(LLMBackend):
    """fn(system, user, attempt) -> str, or a list of strings returned one per call."""

    def __init__(self, fn):
        self.fn, self.calls, self.name = fn, 0, "mock"

    def generate(self, system, user, *, temperature=0.0, max_tokens=350):
        self.calls += 1
        if isinstance(self.fn, list):
            return self.fn[min(self.calls - 1, len(self.fn) - 1)]
        return self.fn(system, user, self.calls)


def make_backend(kind: str, model: str | None = None, base_url: str | None = None) -> LLMBackend | None:
    if kind in (None, "", "none"):
        return None
    if kind == "ollama":
        return OllamaBackend(model or "llama3.1:8b", base_url or "http://localhost:11434")
    if kind == "openai":
        return OpenAICompatBackend(model or "local", base_url or "http://localhost:8080/v1")
    if kind == "hf":
        return HFBackend(model or "Qwen/Qwen2.5-7B-Instruct")
    raise ValueError(f"unknown backend {kind!r}")
