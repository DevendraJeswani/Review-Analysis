"""
utils.py — Shared utilities: logging, text cleaning, language handling
"""

import re
import sys
import unicodedata
from loguru import logger as _logger

# ── Logger setup ───────────────────────────────────────────
_logger.remove()
_logger.add(sys.stderr, level="INFO",
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | <level>{message}</level>",
    colorize=True)

import os
os.makedirs("logs", exist_ok=True)
_logger.add("logs/app.log", level="DEBUG", rotation="10 MB", retention="7 days")

logger = _logger


# ── Regex patterns ─────────────────────────────────────────
_URL_RE     = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE    = re.compile(r"<[^>]+>")
_MENTION_RE = re.compile(r"@\w+")
_REPEAT_RE  = re.compile(r"(.)\1{2,}")
_SPACE_RE   = re.compile(r"\s+")

# Languages to translate to English
_TRANSLATE_LANGS = {"hi", "mr", "bn", "te", "ta", "kn", "ml", "gu", "pa", "ur"}

_translator = None


def _get_translator():
    global _translator
    if _translator is None:
        from deep_translator import GoogleTranslator
        _translator = GoogleTranslator(source="auto", target="en")
    return _translator


def detect_lang(text: str) -> str:
    try:
        if len(text.strip()) < 10:
            return "en"
        from langdetect import detect
        return detect(text)
    except Exception:
        return "en"


def translate_to_english(text: str) -> str:
    try:
        result = _get_translator().translate(text)
        return result if result else text
    except Exception:
        return text


def clean_text(text: str, translate: bool = True) -> str:
    """Full cleaning pipeline: strip noise → translate → normalise."""
    if not text or not isinstance(text, str):
        return ""

    # Strip emojis
    try:
        import emoji
        text = emoji.replace_emoji(text, replace="")
    except Exception:
        pass

    # Remove noise
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)

    # Collapse repeats: "sooooo" → "soo"
    text = _REPEAT_RE.sub(r"\1\1", text)

    # Translate non-English
    if translate:
        lang = detect_lang(text)
        if lang in _TRANSLATE_LANGS:
            text = translate_to_english(text)

    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    text = _SPACE_RE.sub(" ", text).strip()
    return text


def clean_batch(texts: list[str], translate: bool = True) -> list[str]:
    out = []
    for t in texts:
        try:
            out.append(clean_text(t, translate=translate))
        except Exception:
            out.append("")
    return out
