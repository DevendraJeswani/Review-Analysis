"""
sentiment.py — Sentiment analysis for Play Store reviews

Layered approach:
  1. HuggingFace twitter-roberta (handles slang/informal text)
  2. VADER fallback (zero-dependency, rule-based)
  3. Rating-only fallback (for empty/very short texts)

Hinglish/multilingual: clean_text() translates before scoring.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import asyncio
import json
import re

import httpx

import config
from utils import logger, clean_text

# ── Label normalisation for HF model outputs ──────────────
_HF_MAP = {
    "positive": "positive", "negative": "negative", "neutral": "neutral",
    "label_0":  "negative", "label_1":  "neutral",  "label_2": "positive",
}

# ── Singleton model handles ────────────────────────────────
_hf_pipe     = None
_hf_ok       = None   # None=untested  True/False=result
_vader       = None


def _load_hf():
    global _hf_pipe, _hf_ok
    if _hf_ok is not None:
        return _hf_pipe
    try:
        from transformers import pipeline
        logger.info(f"Loading HF model: {config.HF_MODEL} …")
        _hf_pipe = pipeline(
            "sentiment-analysis",
            model=config.HF_MODEL,
            tokenizer=config.HF_MODEL,
            max_length=512,
            truncation=True,
            device=-1,
        )
        _hf_ok = True
        logger.info("HF model loaded.")
    except Exception as e:
        logger.warning(f"HF model unavailable ({e}). Using VADER.")
        _hf_pipe, _hf_ok = None, False
    return _hf_pipe


def _get_vader():
    global _vader
    if _vader is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _vader = SentimentIntensityAnalyzer()
    return _vader


# ── Classifiers ────────────────────────────────────────────

def _vader_score(text: str) -> tuple[str, float]:
    c = _get_vader().polarity_scores(text)["compound"]
    if   c >=  config.VADER_THRESHOLD: return "positive", round((c + 1) / 2, 3)
    elif c <= -config.VADER_THRESHOLD: return "negative", round((1 - c) / 2, 3)
    else:                              return "neutral",  round(1 - abs(c), 3)


def _rating_score(rating: int) -> tuple[str, float]:
    if rating >= 4: return "positive", 1.0
    if rating <= 2: return "negative", 1.0
    return "neutral", 1.0


# ── Data class ─────────────────────────────────────────────

@dataclass
class SentimentResult:
    review_id:    str
    rating:       int
    label:        str    # positive | negative | neutral
    score:        float
    method:       str    # hf_model | vader | rating_only
    original:     str
    cleaned:      str


@dataclass
class SentimentSummary:
    total:        int
    positive:     int
    negative:     int
    neutral:      int
    positive_pct: float
    negative_pct: float
    neutral_pct:  float
    avg_rating:   float
    method_used:  str
    negative_summary: str = ""


# ── Batch classification ───────────────────────────────────

async def _summarize_negative_reviews(negative_texts: list[str]) -> str:
    if not config.GEMINI_API_KEY or not negative_texts:
        return "No negative reviews to summarize or LLM not available."

    # Limit to first 10 reviews to avoid token limits
    texts = negative_texts[:10]
    prompt = f"""Summarize the common negative feedback in bullet format from these app reviews in natural language. Focus on recurring issues, complaints, and suggestions for improvement:

Reviews:
{chr(10).join(f"- {text}" for text in texts)}

Write the summary as clear, structured paragraphs. Cover:
1. The most common complaints (with approximate frequency if possible)
2. Specific bugs or technical issues mentioned
3. UX/design frustrations
4. Suggestions users have made for improvement

Be concise, factual, and avoid repeating individual reviews verbatim."""

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{config.LLM_MODEL}:generateContent?key={config.GEMINI_API_KEY}",
                headers={"Content-Type": "application/json"},
                json={
                    "contents": [
                        {
                            "parts": [{"text": prompt}]
                        }
                    ]
                },
            )
        response_json = resp.json()
        if "candidates" not in response_json:
            logger.error(f"Gemini API error for summary: {response_json}")
            return "Summarization failed due to API error."
        raw = response_json["candidates"][0]["content"]["parts"][0]["text"].strip()
        return raw
    except Exception as e:
        logger.error(f"Negative review summarization failed: {e}")
        return "Summarization failed."


def classify_reviews(reviews: list) -> tuple[list[SentimentResult], SentimentSummary]:
    """
    Classify a list of ReviewItem objects.
    Returns (results_list, summary).
    """
    if not reviews:
        return [], SentimentSummary(0,0,0,0,0,0,0,0,"none")

    logger.info(f"Classifying {len(reviews)} reviews…")

    # Pre-clean all texts
    cleaned_texts = [clean_text(r.text or "") for r in reviews]

    # Try HF batched inference
    pipe = _load_hf()
    hf_preds: list[Optional[tuple[str, float]]] = [None] * len(reviews)

    if pipe:
        for start in range(0, len(reviews), config.BATCH_SIZE):
            batch_idx   = list(range(start, min(start + config.BATCH_SIZE, len(reviews))))
            valid_idx   = [i for i in batch_idx if len(cleaned_texts[i].strip()) >= 3]
            valid_texts = [cleaned_texts[i][:2048] for i in valid_idx]
            if not valid_texts:
                continue
            try:
                preds = pipe(valid_texts)
                for i, p in zip(valid_idx, preds):
                    lbl = _HF_MAP.get(p["label"].lower(), "neutral")
                    hf_preds[i] = (lbl, round(p["score"], 4))
            except Exception as e:
                logger.warning(f"HF batch failed: {e}")

    # Build results
    results = []
    for i, rev in enumerate(reviews):
        txt = cleaned_texts[i]
        if not txt or len(txt.strip()) < 3:
            lbl, sc = _rating_score(rev.rating)
            method  = "rating_only"
        elif hf_preds[i] is not None:
            lbl, sc = hf_preds[i]
            method  = "hf_model"
        else:
            lbl, sc = _vader_score(txt)
            method  = "vader"

        results.append(SentimentResult(
            review_id = rev.review_id,
            rating    = rev.rating,
            label     = lbl,
            score     = sc,
            method    = method,
            original  = rev.text,
            cleaned   = txt,
        ))

    # Summary
    total    = len(results)
    positive = sum(1 for r in results if r.label == "positive")
    negative = sum(1 for r in results if r.label == "negative")
    neutral  = total - positive - negative
    avg_r    = round(sum(r.rating for r in results) / total, 2)
    methods  = [r.method for r in results]
    dominant = max(set(methods), key=methods.count)

    summary = SentimentSummary(
        total        = total,
        positive     = positive,
        negative     = negative,
        neutral      = neutral,
        positive_pct = round(positive / total * 100, 1),
        negative_pct = round(negative / total * 100, 1),
        neutral_pct  = round(neutral  / total * 100, 1),
        avg_rating   = avg_r,
        method_used  = dominant,
    )

    # Summarize negative reviews using LLM
    negative_texts = [r.cleaned for r in results if r.label == "negative" and r.cleaned.strip()]
    summary.negative_summary = asyncio.run(_summarize_negative_reviews(negative_texts))

    logger.info(f"Sentiment done — pos:{positive} neg:{negative} neu:{neutral}")
    return results, summary
