"""Lightweight, optional HTTP client for local Ollama inference."""

from __future__ import annotations

import os
import re
from typing import Any

import requests

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
PREFERRED_MODELS = ("qwen3:4b", "qwen2.5-coder", "llama3.2", "llama3.1", "mistral", "codellama")


def get_ollama_host(base_url: str | None = None) -> str:
    """Resolve the Ollama API base URL from argument or OLLAMA_HOST env var."""
    raw = base_url or os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    return raw.rstrip("/")


def _strip_think_tags(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    return cleaned.strip()


def check_ollama_status(base_url: str | None = None, timeout: float = 2.0) -> dict[str, Any]:
    """Check whether a local Ollama daemon is reachable and list installed models."""
    host = get_ollama_host(base_url)
    try:
        resp = requests.get(f"{host}/api/tags", timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        models = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]

        env_model = os.environ.get("OLLAMA_MODEL")
        selected = None
        if env_model and env_model in models:
            selected = env_model
        else:
            for pref in PREFERRED_MODELS:
                match = next((m for m in models if m.startswith(pref)), None)
                if match:
                    selected = match
                    break
            if selected is None and models:
                selected = models[0]

        return {
            "available": True,
            "base_url": host,
            "models": models,
            "selected_model": selected,
            "error": None,
        }
    except Exception as exc:
        return {
            "available": False,
            "base_url": host,
            "models": [],
            "selected_model": None,
            "error": str(exc),
        }


def generate_ollama_completion(
    prompt: str,
    system_prompt: str = "",
    model: str | None = None,
    base_url: str | None = None,
    timeout: float = 120.0,
    json_mode: bool = False,
) -> dict[str, Any]:
    """Send a completion request to local Ollama without raising on unavailability."""
    status = check_ollama_status(base_url=base_url, timeout=min(timeout, 3.0))
    if not status["available"]:
        return {
            "success": False,
            "model": None,
            "response": "",
            "error": status["error"] or "Ollama service is not available.",
        }

    chosen_model = model or status["selected_model"]
    if not chosen_model:
        return {
            "success": False,
            "model": None,
            "response": "",
            "error": "Ollama is running but no local models are installed.",
        }

    host = status["base_url"]
    body: dict[str, Any] = {
        "model": chosen_model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.15, "num_predict": 600},
    }
    if json_mode:
        body["format"] = "json"
    if system_prompt:
        body["system"] = system_prompt

    # Disable extended thinking on qwen3 models when supported for concise deterministic replies
    if "qwen3" in chosen_model.lower():
        body["think"] = False

    try:
        resp = requests.post(f"{host}/api/generate", json=body, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        raw_text = data.get("response", "")
        return {
            "success": True,
            "model": chosen_model,
            "response": _strip_think_tags(raw_text),
            "error": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "model": chosen_model,
            "response": "",
            "error": str(exc),
        }
