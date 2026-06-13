"""Pluggable LLM provider. Same interface for local Ollama and Claude API.

Used both for answering questions (RAG) and as the distillation *teacher*.
"""
import json

import httpx

from .config import settings


class LLMError(RuntimeError):
    pass


def generate(prompt: str, system: str = "", temperature: float = 0.2) -> str:
    """Return a single text completion from the configured provider."""
    if settings.llm_provider == "ollama":
        return _ollama(prompt, system, temperature)
    if settings.llm_provider == "anthropic":
        return _anthropic(prompt, system, temperature)
    raise LLMError(f"Unknown llm_provider: {settings.llm_provider}")


def _ollama(prompt: str, system: str, temperature: float) -> str:
    url = f"{settings.ollama_host}/api/generate"
    payload = {
        "model": settings.ollama_model,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {"temperature": temperature},
    }
    try:
        r = httpx.post(url, json=payload, timeout=300)
        r.raise_for_status()
    except httpx.HTTPError as e:
        raise LLMError(
            f"Ollama request failed ({e}). Is Ollama running and is "
            f"model '{settings.ollama_model}' pulled?"
        ) from e
    return r.json().get("response", "").strip()


def _anthropic(prompt: str, system: str, temperature: float) -> str:
    if not settings.anthropic_api_key:
        raise LLMError("anthropic_api_key is not set in .env")
    from anthropic import Anthropic

    client = Anthropic(api_key=settings.anthropic_api_key)
    msg = client.messages.create(
        model=settings.anthropic_model,
        max_tokens=2048,
        temperature=temperature,
        system=system or "You are a helpful assistant.",
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in msg.content if block.type == "text").strip()


def generate_json(prompt: str, system: str = "") -> object:
    """Generate and parse a JSON response. Tolerates code fences / stray text."""
    raw = generate(prompt, system=system, temperature=0.1)
    return _extract_json(raw)


def _extract_json(raw: str) -> object:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```", 2)[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Fall back to the first balanced [...] or {...} block.
        for open_c, close_c in (("[", "]"), ("{", "}")):
            i, j = raw.find(open_c), raw.rfind(close_c)
            if i != -1 and j != -1 and j > i:
                try:
                    return json.loads(raw[i : j + 1])
                except json.JSONDecodeError:
                    pass
        raise LLMError(f"Could not parse JSON from model output: {raw[:200]}")


def health() -> dict:
    """Quick check that the configured provider is reachable."""
    try:
        if settings.llm_provider == "ollama":
            r = httpx.get(f"{settings.ollama_host}/api/tags", timeout=5)
            r.raise_for_status()
            models = [m["name"] for m in r.json().get("models", [])]
            return {"ok": True, "provider": "ollama", "models": models}
        if settings.llm_provider == "anthropic":
            return {"ok": bool(settings.anthropic_api_key), "provider": "anthropic"}
    except Exception as e:  # noqa: BLE001 - surfaced to the UI
        return {"ok": False, "provider": settings.llm_provider, "error": str(e)}
    return {"ok": False, "provider": settings.llm_provider}
