"""AI-detector adapters. Each returns a document score (0 = human, 1 = AI)
plus scored character spans so we can tell which paragraphs got flagged.

Response formats change; the parsers are defensive and keep the raw JSON so
you can check fields if a score looks wrong."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import requests

import config


@dataclass
class DetectResult:
    name: str
    doc_score: float | None = None
    label: str = ""
    spans: list = field(default_factory=list)   # (start, end, score)
    raw: dict | None = None
    error: str = ""


def _locate(text: str, needle: str, cursor: int) -> tuple[int, int] | None:
    needle = needle.strip()
    if not needle:
        return None
    i = text.find(needle, cursor)
    if i < 0:
        i = text.find(needle)
    if i < 0 and len(needle) > 40:   # detectors sometimes normalise whitespace/quotes
        i = text.find(needle[:40])
    return (i, i + len(needle)) if i >= 0 else None


class GPTZero:
    name = "GPTZero"

    @staticmethod
    def available() -> bool:
        return bool(config.GPTZERO_API_KEY)

    def detect(self, text: str) -> DetectResult:
        r = requests.post(config.GPTZERO_URL, timeout=120,
                          headers={"x-api-key": config.GPTZERO_API_KEY, "Content-Type": "application/json",
                                   "Accept": "application/json"},
                          json={"document": text, "multilingual": False})
        r.raise_for_status()
        data = r.json()
        doc = (data.get("documents") or [{}])[0]
        probs = doc.get("class_probabilities") or {}
        score = probs.get("ai")
        if score is None:
            score = doc.get("completely_generated_prob")
        if probs.get("mixed") is not None and score is not None:
            score = min(1.0, score + 0.5 * probs["mixed"])   # count half of 'mixed' as AI
        spans, cursor = [], 0
        for s in doc.get("sentences", []):
            loc = _locate(text, s.get("sentence", ""), cursor)
            if loc:
                spans.append((loc[0], loc[1], float(s.get("generated_prob", 0) or 0)))
                cursor = loc[1]
        return DetectResult(self.name, score, doc.get("predicted_class", ""), spans, data)


class Pangram:
    name = "Pangram"

    @staticmethod
    def available() -> bool:
        return bool(config.PANGRAM_API_KEY)

    def _poll(self, task_id: str) -> dict:
        for _ in range(60):
            r = requests.get(f"{config.PANGRAM_TASK_URL}/{task_id}", timeout=60,
                             headers={"x-api-key": config.PANGRAM_API_KEY})
            r.raise_for_status()
            d = r.json()
            if d.get("stage") in ("STAGE_SUCCESS", "STAGE_FAILED") or "windows" in d:
                return d
            time.sleep(2)
        raise TimeoutError("Pangram task did not finish in time")

    def detect(self, text: str) -> DetectResult:
        headers = {"x-api-key": config.PANGRAM_API_KEY, "Content-Type": "application/json"}
        r = requests.post(config.PANGRAM_URL, timeout=120, headers=headers, json={"text": text})
        r.raise_for_status()
        data = r.json()
        if "task_id" in data and "windows" not in data:      # async API variant
            data = self._poll(data["task_id"])
        frac_ai = data.get("fraction_ai")
        frac_assist = data.get("fraction_ai_assisted") or 0.0
        score = None if frac_ai is None else min(1.0, frac_ai + 0.5 * frac_assist)
        if score is None and "ai_likelihood" in data:
            score = data["ai_likelihood"]
        spans, cursor = [], 0
        for w in data.get("windows", []):
            s = w.get("ai_assistance_score", w.get("ai_likelihood", 0)) or 0
            loc = _locate(text, w.get("text", ""), cursor) if w.get("text") else None
            if not loc and w.get("start_index") is not None:
                loc = (w["start_index"], w["end_index"])
            if loc:
                spans.append((loc[0], loc[1], float(s)))
                cursor = loc[1]
        return DetectResult(self.name, score, data.get("prediction_short") or data.get("headline", ""), spans, data)


class Sapling:
    """Free trial keys: 50,000 characters per 24 hours (about 8 scans of a 1,000-word article)."""
    name = "Sapling"

    @staticmethod
    def available() -> bool:
        return bool(config.SAPLING_API_KEY)

    def detect(self, text: str) -> DetectResult:
        r = requests.post(config.SAPLING_URL, timeout=120,
                          json={"key": config.SAPLING_API_KEY, "text": text, "sent_scores": True})
        r.raise_for_status()
        data = r.json()
        spans, cursor = [], 0
        for s in data.get("sentence_scores", []):
            if s.get("start") is not None and s.get("end") is not None:
                loc = (s["start"], s["end"])
            else:
                loc = _locate(text, s.get("sentence", ""), cursor)
            if loc:
                spans.append((loc[0], loc[1], float(s.get("score", 0) or 0)))
                cursor = loc[1]
        return DetectResult(self.name, data.get("score"), data.get("verdict", ""), spans, data)


class Originality:
    name = "Originality.ai"

    @staticmethod
    def available() -> bool:
        return bool(config.ORIGINALITY_API_KEY)

    def detect(self, text: str) -> DetectResult:
        r = requests.post(config.ORIGINALITY_URL, timeout=120,
                          headers={"X-OAI-API-KEY": config.ORIGINALITY_API_KEY, "Content-Type": "application/json",
                                   "Accept": "application/json"},
                          json={"content": text})
        r.raise_for_status()
        data = r.json()
        body = data.get("data", data)
        score = (body.get("score") or {}).get("ai")
        if score is None:
            score = (body.get("ai") or {}).get("score") if isinstance(body.get("ai"), dict) else None
        spans, cursor = [], 0
        for b in body.get("blocks", []):
            res = b.get("result") or {}
            s = res.get("fake", res.get("ai"))
            loc = _locate(text, b.get("text", ""), cursor)
            if loc and s is not None:
                spans.append((loc[0], loc[1], float(s)))
                cursor = loc[1]
        return DetectResult(self.name, score, "", spans, data)


class LocalAI:
    """Free local scorer (perplexity + burstiness + tells, optional classifier). See localdetect.py."""
    name = "Local AI"

    @staticmethod
    def available() -> bool:
        import localdetect
        return localdetect.available()

    def detect(self, text: str) -> DetectResult:
        import localdetect
        score, spans = localdetect.score_text(text)
        return DetectResult(self.name, score, "", spans, None)


ALL_DETECTORS = [LocalAI, Sapling, GPTZero, Pangram, Originality]


def available_detectors() -> list:
    return [cls() for cls in ALL_DETECTORS if cls.available()]


def run_all(text: str, detectors: list) -> list[DetectResult]:
    out = []
    for d in detectors:
        try:
            out.append(d.detect(text))
        except Exception as e:
            out.append(DetectResult(d.name, error=f"{type(e).__name__}: {e}"[:300]))
    return out


def block_scores(results: list[DetectResult], spans: list[tuple[int, int]]) -> list[float | None]:
    """Score each block = max over detectors of the overlap-weighted mean of span scores."""
    scores: list[float | None] = []
    for (bs, be) in spans:
        best = None
        for res in results:
            tot, wsum = 0.0, 0
            for (s, e, sc) in res.spans:
                ov = min(be, e) - max(bs, s)
                if ov > 0:
                    tot += sc * ov
                    wsum += ov
            if wsum:
                v = tot / wsum
                best = v if best is None else max(best, v)
        scores.append(best)
    return scores