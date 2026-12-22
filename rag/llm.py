"""Thin LLM wrapper. Supports Groq / OpenAI / Gemini / Ollama (OpenAI-compatible) and Anthropic.
The provider is picked from LLM_PROVIDER, or auto-detected from whichever API key is set."""
from __future__ import annotations

import os

from . import config

OPENAI_COMPAT = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "openai": (None, "OPENAI_API_KEY", "gpt-4o-mini"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemini-2.5-flash"),
    "ollama": ("http://localhost:11434/v1", None, "llama3.1:8b"),
}


def provider() -> str:
    p = config.LLM_PROVIDER
    if p:
        return p
    for name, env in [("anthropic", "ANTHROPIC_API_KEY"), ("groq", "GROQ_API_KEY"),
                      ("gemini", "GEMINI_API_KEY"), ("openai", "OPENAI_API_KEY")]:
        if os.getenv(env):
            return name
    return "none"


def model_name() -> str:
    p = provider()
    if config.LLM_MODEL:
        return config.LLM_MODEL
    if p == "anthropic":
        return "claude-haiku-5-5"
    return OPENAI_COMPAT.get(p, (None, None, ""))[2]


def chat(system: str, user: str) -> str:
    p = provider()
    if p == "none":
        raise RuntimeError("No LLM configured")
    if p == "anthropic":
        import anthropic
        client = anthropic.Anthropic()
        msg = client.messages.create(model=model_name(), max_tokens=700,
                                     system=system, messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in msg.content if b.type == "text")
    from openai import OpenAI
    base, key_env, _ = OPENAI_COMPAT[p]
    client = OpenAI(base_url=base, api_key=os.getenv(key_env) if key_env else "ollama")
    r = client.chat.completions.create(model=model_name(), temperature=config.LLM_TEMPERATURE, max_tokens=700,
                                       messages=[{"role": "system", "content": system},
                                                 {"role": "user", "content": user}])
    return r.choices[0].message.content or ""


def chat_stream(system: str, user: str):
    """Yield the answer text in pieces as the model writes it."""
    p = provider()
    if p == "none":
        raise RuntimeError("No LLM configured")
    if p == "anthropic":
        import anthropic
        with anthropic.Anthropic().messages.stream(
                model=model_name(), max_tokens=700, system=system,
                messages=[{"role": "user", "content": user}]) as stream:
            yield from stream.text_stream
        return
    from openai import OpenAI
    base, key_env, _ = OPENAI_COMPAT[p]
    client = OpenAI(base_url=base, api_key=os.getenv(key_env) if key_env else "ollama")
    for ev in client.chat.completions.create(model=model_name(), temperature=config.LLM_TEMPERATURE,
                                             max_tokens=700, stream=True,
                                             messages=[{"role": "system", "content": system},
                                                       {"role": "user", "content": user}]):
        if ev.choices and ev.choices[0].delta.content:
            yield ev.choices[0].delta.content
