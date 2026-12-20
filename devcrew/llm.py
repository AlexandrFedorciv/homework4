"""Role-based model factory: every agent role can use a different provider/model.

LLM_PROVIDER = local | ollama | groq | openai | anthropic. MODEL_<ROLE> (e.g. MODEL_CODER) overrides
the model for one role, LLM_MODEL for all roles.
"""
import os

STRONG, FAST = "strong", "fast"
ROLE_TIER = {"planner": STRONG, "coder": STRONG, "tester": FAST, "reviewer": STRONG, "supervisor": FAST}
PROVIDERS = {  # provider -> (base url, key env var, {tier: default model})
    "anthropic": (None, "ANTHROPIC_API_KEY", {STRONG: "claude-opus-5-5", FAST: "claude-sonnet-5-5"}),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", {STRONG: "openai/gpt-oss-120b", FAST: "openai/gpt-oss-20b"}),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", {STRONG: "gpt-5", FAST: "gpt-5-mini"}),
    "ollama": ("http://localhost:11434/v1", None, {STRONG: "qwen3:8b", FAST: "qwen3:8b"}),
    # llama.cpp llama-server (what Unsloth ships), LM Studio, vLLM: no key, serves whatever it loaded.
    "local": ("http://127.0.0.1:8080/v1", None, {STRONG: "local", FAST: "local"}),
}


def model_name(role, provider):
    return os.getenv(f"MODEL_{role.upper()}") or os.getenv("LLM_MODEL") or PROVIDERS[provider][2][ROLE_TIER[role]]


def make_llm(role, provider=None):
    provider = provider or os.getenv("LLM_PROVIDER", "local")
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider '{provider}'. Use one of: {', '.join(PROVIDERS)}")
    base, key_var, _ = PROVIDERS[provider]
    model = model_name(role, provider)
    timeout = float(os.getenv("LLM_TIMEOUT", 600))  # slow local models need long timeouts
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, max_tokens=16000, timeout=timeout)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model, base_url=os.getenv("LLM_BASE_URL") or base, timeout=timeout,
                      api_key=os.getenv(key_var, "") if key_var else "not-needed", temperature=0)
