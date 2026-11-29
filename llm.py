
"""Gemini-only LLM client with token and cost tracking."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import config


@dataclass
class Usage:
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    by_model: dict = field(default_factory=dict)
    _lock: threading.Lock = field(
        default_factory=threading.Lock,
        repr=False,
    )

    def add(
        self,
        model: str,
        tin: int,
        tout: int,
        price: tuple[float, float],
    ) -> None:
        cost = tin / 1e6 * price[0] + tout / 1e6 * price[1]

        with self._lock:
            self.calls += 1
            self.tokens_in += tin
            self.tokens_out += tout
            self.cost += cost

            stats = self.by_model.setdefault(
                model,
                {
                    "calls": 0,
                    "in": 0,
                    "out": 0,
                    "cost": 0.0,
                },
            )

            stats["calls"] += 1
            stats["in"] += tin
            stats["out"] += tout
            stats["cost"] += cost


def _retry(fn, tries: int = 4):
    delay = 2.0

    for attempt in range(tries):
        try:
            return fn()

        except Exception as exc:
            message = str(exc).lower()

            transient = any(
                marker in message
                for marker in (
                    "rate",
                    "overloaded",
                    "429",
                    "timeout",
                    "503",
                    "502",
                    "resource_exhausted",
                )
            )

            if attempt == tries - 1 or not transient:
                raise

            time.sleep(delay)
            delay *= 2


_clients: dict = {}


def _gemini(
    system: str,
    user: str,
    model: str,
    temperature: float,
    max_tokens: int,
):
    from google import genai
    from google.genai import types

    if not config.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is missing in .env")

    if "gemini" not in _clients:
        _clients["gemini"] = genai.Client(
            api_key=config.GEMINI_API_KEY
        )

    client = _clients["gemini"]

    def go():
        return client.models.generate_content(
            model=model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )

    response = _retry(go)

    output = response.text or ""

    metadata = getattr(response, "usage_metadata", None)

    tokens_in = getattr(
        metadata,
        "prompt_token_count",
        0,
    ) or 0

    tokens_out = getattr(
        metadata,
        "candidates_token_count",
        0,
    ) or 0

    return output, tokens_in, tokens_out


def call_llm(
    name: str,
    system: str,
    user: str,
    *,
    temperature: float = 0.7,
    max_tokens: int = 4000,
    usage: Usage | None = None,
) -> str:
    """Generate text using a configured Gemini model."""

    if name not in config.MODELS:
        raise ValueError(f"Unknown model: {name}")

    model_config = config.MODELS[name]

    if not config.ready(name):
        raise RuntimeError(
            "Gemini is not configured. Check GEMINI_API_KEY and GEMINI_MODEL in .env"
        )

    output, tokens_in, tokens_out = _gemini(
        system=system,
        user=user,
        model=model_config["model"],
        temperature=temperature,
        max_tokens=max_tokens,
    )

    if usage is not None:
        usage.add(
            model_config["model"],
            tokens_in,
            tokens_out,
            model_config["price"],
        )

    return output.strip()
