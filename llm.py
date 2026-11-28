"""One call_llm() for Claude and OpenAI, with token and cost tracking."""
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
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, model: str, tin: int, tout: int, price: tuple[float, float]) -> None:
        c = tin / 1e6 * price[0] + tout / 1e6 * price[1]
        with self._lock:
            self.calls += 1
            self.tokens_in += tin
            self.tokens_out += tout
            self.cost += c
            m = self.by_model.setdefault(model, {"calls": 0, "in": 0, "out": 0, "cost": 0.0})
            m["calls"] += 1
            m["in"] += tin
            m["out"] += tout
            m["cost"] += c


def _retry(fn, tries: int = 4):
    delay = 2.0
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # rate limits / transient errors
            msg = str(e).lower()
            transient = any(k in msg for k in ("rate", "overloaded", "529", "429", "timeout", "503", "502"))
            if i == tries - 1 or not transient:
                raise
            time.sleep(delay)
            delay *= 2


_clients: dict = {}


def _openai(system: str, user: str, model: str, temperature: float, max_tokens: int):
    from openai import OpenAI

    if not config.OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is missing in .env")
    if "openai" not in _clients:
        _clients["openai"] = OpenAI(api_key=config.OPENAI_API_KEY)
    client = _clients["openai"]
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]

    opts = {"temperature": temperature}
    if config.OPENAI_REASONING_EFFORT:
        opts["reasoning_effort"] = config.OPENAI_REASONING_EFFORT

    def go():
        kwargs = dict(model=model, messages=msgs,
                      max_completion_tokens=max_tokens + config.OPENAI_REASONING_HEADROOM, **opts)
        return client.chat.completions.create(**kwargs)

    resp = None
    for _ in range(3):
        try:
            resp = _retry(go)
            break
        except Exception as e:
            # Drop settings a model doesn't accept (e.g. temperature on reasoning models), then retry.
            msg = str(e).lower()
            dropped = [k for k in list(opts) if k in msg]
            if not dropped:
                raise
            for k in dropped:
                opts.pop(k)
    if resp is None:
        raise RuntimeError("OpenAI request failed after removing unsupported settings")
    text = resp.choices[0].message.content or ""
    tin = resp.usage.prompt_tokens if resp.usage else 0
    tout = resp.usage.completion_tokens if resp.usage else 0
    return text, tin, tout


def _anthropic(system: str, user: str, model: str, temperature: float, max_tokens: int):
    import anthropic

    if not config.ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY is missing in .env")
    if "anthropic" not in _clients:
        _clients["anthropic"] = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    client = _clients["anthropic"]

    def go(with_temp: bool = True):
        kwargs = dict(model=model, max_tokens=max_tokens, system=system,
                      messages=[{"role": "user", "content": user}])
        if with_temp:
            kwargs["temperature"] = min(temperature, 1.0)
        return client.messages.create(**kwargs)

    try:
        resp = _retry(go)
    except Exception as e:
        if "temperature" in str(e).lower():
            resp = _retry(lambda: go(False))
        else:
            raise
    text = "".join(getattr(b, "text", "") for b in resp.content)
    return text, resp.usage.input_tokens, resp.usage.output_tokens


def call_llm(name: str, system: str, user: str, *, temperature: float = 0.7, max_tokens: int = 4000,
             usage: Usage | None = None) -> str:
    """name: a key of config.MODELS ('claude', 'openai', 'claude_fast', 'openai_fast')."""
    m = config.MODELS[name]
    if not m["model"]:
        raise RuntimeError(f"No model id set for {m['label']}. Check .env (OPENAI_MODEL / CLAUDE_MODEL).")
    fn = _anthropic if m["provider"] == "anthropic" else _openai
    text, tin, tout = fn(system, user, m["model"], temperature, max_tokens)
    if usage is not None:
        usage.add(m["model"], tin, tout, m["price"])
    return text.strip()