"""
market.py — Market research for a Play Store app

Pipeline:
  1. DuckDuckGo web searches (no API key needed)
  2. Gemini LLM synthesis (needs GEMINI_API_KEY)
  3. Rule-based fallback (works with zero API keys)

Every estimated field is tagged [ESTIMATED].
Every sourced field is tagged [SOURCE: ...].
"""

from __future__ import annotations
import asyncio
import json
import re
from dataclasses import dataclass, field

import httpx

import config
from utils import logger


@dataclass
class MarketData:
    company_name: str = ""
    valuation:    str = "[ESTIMATED] Not publicly disclosed"
    downloads:    str = ""
    market_size:  str = "[ESTIMATED] Data unavailable"
    growth_rate:  str = "[ESTIMATED] Data unavailable"
    competitors:  list[str] = field(default_factory=list)
    usp:          str = ""
    summary:      str = ""
    data_note:    str = ""


# ── Web search ─────────────────────────────────────────────

async def _search(query: str) -> str:
    """DuckDuckGo HTML scrape — no API key needed."""
    try:
        async with httpx.AsyncClient(timeout=config.WEB_TIMEOUT) as client:
            r = await client.get(
                "https://html.duckduckgo.com/html/",
                params={"q": query},
                headers={"User-Agent": "Mozilla/5.0 (compatible; research-bot/1.0)"},
            )
        snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', r.text, re.S)
        return "\n".join(re.sub(r"<[^>]+>", "", s).strip() for s in snippets[:5])
    except Exception as e:
        logger.debug(f"Web search failed for '{query}': {e}")
        return ""


# ── LLM synthesis ──────────────────────────────────────────

async def _llm_research(app_name, package_id, category, installs, rating, ctx) -> MarketData:
    if not config.GEMINI_API_KEY:
        return _rule_based(app_name, package_id, category, installs, rating)

    prompt = f"""You are a market research analyst. Provide structured market research for this mobile app.

App: {app_name}
Package ID: {package_id}
Category: {category}
Installs (Play Store): {installs}
Rating: {rating}/5

Web search context:
{ctx or "No web results available."}

Respond ONLY with valid JSON (no markdown fences, no explanation):
{{
  "company_name": "developer or company name",
  "valuation": "valuation or [ESTIMATED] Not publicly disclosed",
  "downloads": "download count with source tag",
  "market_size": "global market size for this category",
  "growth_rate": "annual growth rate",
  "competitors": ["3 to 5 competitor app names"],
  "usp": "unique selling proposition vs competitors",
  "summary": "2-3 sentence market overview"
}}

Rules: prefix uncertain data with [ESTIMATED], confirmed data with [SOURCE: Play Store] or [SOURCE: Web]."""

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{config.LLM_MODEL}:generateContent?key={config.GEMINI_API_KEY}",
                headers={
                    "Content-Type": "application/json",
                },
                json={
                    "contents": [
                        {
                            "parts": [
                                {"text": prompt}
                            ]
                        }
                    ]
                },
            )
        response_json = resp.json()
        if "candidates" not in response_json:
            logger.error(f"Gemini API error response: {response_json}")
            return _rule_based(app_name, package_id, category, installs, rating)
        raw  = response_json["candidates"][0]["content"]["parts"][0]["text"].strip()
        raw  = re.sub(r"^```json\s*|```$", "", raw, flags=re.M).strip()
        p    = json.loads(raw)
        return MarketData(
            company_name = p.get("company_name", ""),
            valuation    = p.get("valuation", "[ESTIMATED] Not publicly disclosed"),
            downloads    = p.get("downloads", installs),
            market_size  = p.get("market_size", "[ESTIMATED] Data unavailable"),
            growth_rate  = p.get("growth_rate", "[ESTIMATED] Data unavailable"),
            competitors  = p.get("competitors", []),
            usp          = p.get("usp", ""),
            summary      = p.get("summary", ""),
            data_note    = "LLM-synthesised from Play Store + web search",
        )
    except Exception as e:
        logger.error(f"LLM market research failed: {e}")
        return _rule_based(app_name, package_id, category, installs, rating)


# ── Rule-based fallback ────────────────────────────────────

def _rule_based(app_name, package_id, category, installs, rating) -> MarketData:
    cat = (category or "").lower()
    key = next((k for k in config.CATEGORY_MARKET if k in cat), None)
    mkt_size, growth = config.CATEGORY_MARKET.get(
        key, ("[ESTIMATED] $10B+", "[ESTIMATED] 8% YoY"))
    competitors = config.COMPETITOR_MAP.get(key, ["Top apps in this category"])

    parts        = package_id.split(".")
    company_name = parts[1].title() if len(parts) >= 2 else app_name

    return MarketData(
        company_name = f"{company_name}",
        valuation    = "[ESTIMATED] Not publicly disclosed",
        downloads    = f"[SOURCE: Play Store] {installs}",
        market_size  = f"[ESTIMATED] {mkt_size} globally (2024)",
        growth_rate  = f"[ESTIMATED] {growth}",
        competitors  = competitors[:5],
        usp          = (f"[ESTIMATED] {app_name} operates in the {category or 'mobile app'} "
                        f"space with a {rating}/5 average rating"),
        summary      = (
            f"{app_name} is a {category or 'mobile'} app with {installs} installs on Google Play. "
            f"The global {category or 'mobile app'} market is estimated at {mkt_size}, "
            f"growing at {growth}. "
            f"Key competitors include: {', '.join(competitors[:3])}."
        ),
        data_note = (
            "Rule-based estimates used (set GEMINI_API_KEY in .env for LLM-enhanced research)."
        ),
    )


# ── Entry point ────────────────────────────────────────────

async def research_market(
    app_name:   str,
    package_id: str,
    category:   str   = "",
    installs:   str   = "Unknown",
    rating:     float = 0.0,
) -> MarketData:
    logger.info(f"Market research: {app_name}…")

    # Parallel web searches
    queries = [
        f"{app_name} company valuation funding",
        f"{app_name} app market share competitors 2024",
        f"{category} mobile app market size 2024",
    ]
    results = await asyncio.gather(*[_search(q) for q in queries], return_exceptions=True)
    ctx = "\n\n".join(r for r in results if isinstance(r, str) and r.strip())

    return await _llm_research(app_name, package_id, category, installs, rating, ctx)
