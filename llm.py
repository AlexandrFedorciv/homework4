"""Chat providers with one interface: turn(user_text, tool_results) -> (text, [(call_id, name, args)]).

anthropic -> native Anthropic SDK.  groq / ollama / openai -> OpenAI-compatible chat completions over HTTP.
Each provider keeps its own message history in its own wire format.
"""
import json
import os
import time
import urllib.error
import urllib.request

import anthropic

# Models that accept server-side refusal fallbacks; other models reject the parameter.
FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}

PRESETS = {  # provider -> (base url, api key env var, default model)
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    "ollama": ("http://localhost:11434/v1", None, "qwen3:8b"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", None),
    # llama.cpp llama-server (also what Unsloth Studio ships), LM Studio, vLLM ... no key.
    "local": ("http://127.0.0.1:8080/v1", None, "local"),
}


class LLMError(Exception):
    pass


class AnthropicChat:
    def __init__(self, system, tools, model=None):
        self.client = anthropic.Anthropic()
        self.model = model or os.getenv("LLM_MODEL") or "claude-opus-5-5"
        self.system = system
        self.tools = [{"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]} for t in tools]
        self.messages = []

    def turn(self, user_text=None, results=()):
        content = [{"type": "tool_result", "tool_use_id": cid, "content": out, "is_error": err} for cid, out, err in results]
        if user_text:
            content.append({"type": "text", "text": user_text})
        self.messages.append({"role": "user", "content": content})
        # A request declined by the safety classifiers is re-run on another model.
        extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"} if self.model in FALLBACK_MODELS else {}
        response = self.client.beta.messages.create(
            model=self.model, max_tokens=16000, system=self.system, tools=self.tools, messages=self.messages,
            thinking={"type": "adaptive"}, output_config={"effort": "medium"}, **extra)
        if response.stop_reason in ("refusal", "max_tokens"):
            raise LLMError(f"Model stopped with stop_reason={response.stop_reason}")
        self.messages.append({"role": "assistant", "content": response.content})  # thinking blocks must go back unchanged
        text = "".join(b.text for b in response.content if b.type == "text")
        return text, [(b.id, b.name, b.input) for b in response.content if b.type == "tool_use"]


class OpenAICompatibleChat:
    def __init__(self, system, tools, provider="groq", model=None):
        base, key_var, default_model = PRESETS[provider]
        self.base = os.getenv("LLM_BASE_URL") or base
        self.key = os.getenv(key_var, "") if key_var else ""
        self.model = model or os.getenv("LLM_MODEL") or default_model
        if not self.model:
            raise LLMError(f"Set LLM_MODEL for provider '{provider}'.")
        self.tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                         "parameters": t["input_schema"]}} for t in tools]
        self.messages = [{"role": "system", "content": system}]

    def _post(self, body):
        request = urllib.request.Request(
            f"{self.base.rstrip('/')}/chat/completions", data=json.dumps(body).encode(),
            # Cloudflare-fronted APIs reject urllib's default User-Agent.
            headers={"Content-Type": "application/json", "User-Agent": "homework4-crew", "Authorization": f"Bearer {self.key}"})
        timeout = float(os.getenv("LLM_TIMEOUT", 300))  # seconds per request; slow local models need more
        for attempt in range(5):
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    return json.load(response)
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                if e.code in (429, 500, 502, 503) and attempt < 4:  # free tiers rate-limit often
                    time.sleep(float(e.headers.get("retry-after") or 2 ** attempt * 5))
                    continue
                raise LLMError(f"HTTP {e.code}: {detail}")
            except urllib.error.URLError as e:
                raise LLMError(f"Cannot reach {self.base}: {e.reason}")
            except TimeoutError:
                raise LLMError(f"No answer from {self.base} within {timeout:.0f} s (raise LLM_TIMEOUT for slow local models).")

    def turn(self, user_text=None, results=()):
        self.messages += [{"role": "tool", "tool_call_id": cid, "content": out} for cid, out, _ in results]
        if user_text:
            self.messages.append({"role": "user", "content": user_text})
        msg = self._post({"model": self.model, "messages": self.messages, "tools": self.tools, "temperature": 0})["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        # Keep only standard fields; some servers reject their own extras (e.g. "reasoning") when sent back.
        self.messages.append({"role": "assistant", "content": msg.get("content") or "", **({"tool_calls": calls} if calls else {})})
        parsed = []
        for c in calls:
            try:
                args = json.loads(c["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = None  # the agent loop answers with an error so the model can retry
            parsed.append((c["id"], c["function"]["name"], args))
        return msg.get("content") or "", parsed


def make_chat(provider, system, tools):
    if provider == "anthropic":
        return AnthropicChat(system, tools)
    if provider in PRESETS:
        return OpenAICompatibleChat(system, tools, provider)
    raise LLMError(f"Unknown provider '{provider}'. Use anthropic, groq, openai, ollama or local.")
