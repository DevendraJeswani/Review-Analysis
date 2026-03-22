"""
scraper.py — Google Play Store data fetcher
Fetches app metadata + up to MAX_REVIEWS reviews.
Anti-blocking: random delays, batched pages, exponential backoff.
"""

import asyncio
import random
import re
from dataclasses import dataclass, field
from typing import Optional

from google_play_scraper import app as gps_app, reviews as gps_reviews, Sort
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

import config
from utils import logger


# ── Data classes ───────────────────────────────────────────

@dataclass
class ReviewItem:
    review_id: str
    username:  str
    rating:    int
    text:      str
    thumbs_up: int
    at:        str
    reply:     Optional[str] = None


@dataclass
class AppMeta:
    package_id:     str
    title:          str
    developer:      str
    category:       str
    rating:         float
    ratings_count:  int
    installs:       str
    installs_min:   int
    description:    str
    icon_url:       str
    free:           bool
    content_rating: str
    version:        str


@dataclass
class ScrapeResult:
    package_id:    str
    meta:          Optional[AppMeta] = None
    reviews:       list[ReviewItem]  = field(default_factory=list)
    total_fetched: int               = 0
    errors:        list[str]         = field(default_factory=list)
    success:       bool              = True


# ── Package ID extraction ──────────────────────────────────

_PKG_RE = re.compile(
    r"(?:id=|market://details\?id=)"
    r"([a-zA-Z][a-zA-Z0-9_]*(?:\.[a-zA-Z][a-zA-Z0-9_]*)+)"
)


def extract_package_id(url_or_id: str) -> str:
    """Extract package ID from a Play Store URL or return a bare package ID as-is."""
    s = url_or_id.strip()
    m = _PKG_RE.search(s)
    if m:
        return m.group(1)
    if re.match(r"^[a-zA-Z][a-zA-Z0-9_]*(\.[a-zA-Z][a-zA-Z0-9_]*)+$", s):
        return s
    raise ValueError(
        f"Cannot parse package ID from: '{s}'\n"
        "Expected a Play Store URL or package ID like 'com.example.app'"
    )


# ── Metadata ───────────────────────────────────────────────

def _parse_installs(s: str) -> int:
    try:
        return int(re.sub(r"[^0-9]", "", s))
    except Exception:
        return 0


@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def _fetch_meta_sync(package_id: str) -> AppMeta:
    raw = gps_app(package_id, lang=config.DEFAULT_LANG, country=config.DEFAULT_COUNTRY)
    return AppMeta(
        package_id    = package_id,
        title         = raw.get("title", ""),
        developer     = raw.get("developer", ""),
        category      = raw.get("genre", ""),
        rating        = raw.get("score", 0.0),
        ratings_count = raw.get("ratings", 0),
        installs      = raw.get("installs", "Unknown"),
        installs_min  = _parse_installs(raw.get("installs", "0")),
        description   = (raw.get("description", "") or "")[:500],
        icon_url      = raw.get("icon", ""),
        free          = raw.get("free", True),
        content_rating = raw.get("contentRating", ""),
        version       = raw.get("version", ""),
    )


async def fetch_meta(package_id: str) -> Optional[AppMeta]:
    try:
        loop = asyncio.get_event_loop()
        meta = await loop.run_in_executor(None, _fetch_meta_sync, package_id)
        logger.info(f"Meta fetched: {meta.title}")
        return meta
    except Exception as e:
        logger.error(f"Meta fetch failed: {e}")
        return None


# ── Reviews ────────────────────────────────────────────────

def _parse_review(r: dict) -> ReviewItem:
    return ReviewItem(
        review_id = r.get("reviewId", ""),
        username  = r.get("userName", "Anonymous"),
        rating    = int(r.get("score", 0)),
        text      = r.get("content", "") or "",
        thumbs_up = r.get("thumbsUpCount", 0),
        at        = str(r.get("at", "")),
        reply     = r.get("replyContent"),
    )


def _fetch_page_sync(package_id, count, token, country, lang):
    return gps_reviews(
        package_id,
        lang=lang, country=country,
        sort=Sort.NEWEST,
        count=count,
        continuation_token=token,
    )


async def fetch_reviews(package_id: str, max_reviews: int = config.MAX_REVIEWS) -> list[ReviewItem]:
    max_reviews = min(max_reviews, config.MAX_REVIEWS)
    reviews, token = [], None
    loop = asyncio.get_event_loop()

    logger.info(f"Fetching up to {max_reviews} reviews for {package_id}…")

    while len(reviews) < max_reviews:
        batch = min(config.PAGE_SIZE, max_reviews - len(reviews))
        try:
            raw, token = await loop.run_in_executor(
                None, _fetch_page_sync, package_id, batch, token,
                config.DEFAULT_COUNTRY, config.DEFAULT_LANG
            )
        except Exception as e:
            logger.warning(f"Page fetch stopped: {e}")
            break

        if not raw:
            break

        reviews.extend(_parse_review(r) for r in raw)
        logger.info(f"  Fetched {len(reviews)} reviews so far…")

        if token is None or len(raw) < batch:
            break

        await asyncio.sleep(random.uniform(config.MIN_DELAY, config.MAX_DELAY))

    logger.info(f"Total reviews fetched: {len(reviews)}")
    return reviews


# ── Combined entry point ───────────────────────────────────

async def scrape_app(package_id: str, max_reviews: int = config.MAX_REVIEWS) -> ScrapeResult:
    result = ScrapeResult(package_id=package_id)

    meta_task    = asyncio.create_task(fetch_meta(package_id))
    reviews_task = asyncio.create_task(fetch_reviews(package_id, max_reviews))

    meta, reviews = await asyncio.gather(meta_task, reviews_task, return_exceptions=True)

    if isinstance(meta, Exception):
        result.errors.append(f"Metadata: {meta}")
        result.success = False
    else:
        result.meta = meta

    if isinstance(reviews, Exception):
        result.errors.append(f"Reviews: {reviews}")
        result.success = False
    else:
        result.reviews      = reviews
        result.total_fetched = len(reviews)

    return result
