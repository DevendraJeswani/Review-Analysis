"""
cache.py — Disk-based cache with TTL
Keyed by module + package_id. Default TTL: 1 hour.
"""

import hashlib
import json
import os
from typing import Any, Optional

import diskcache

import config
from utils import logger

os.makedirs(config.CACHE_DIR, exist_ok=True)
_cache = diskcache.Cache(config.CACHE_DIR, size_limit=2**30)


def _key(module: str, package_id: str, extra: str = "") -> str:
    raw = f"{module}:{package_id}:{extra}"
    h   = hashlib.md5(raw.encode()).hexdigest()[:12]
    return f"{h}:{module}:{package_id}"


def get(module: str, package_id: str) -> Optional[Any]:
    v = _cache.get(_key(module, package_id))
    if v is not None:
        logger.debug(f"Cache HIT  [{module}] {package_id}")
    return v


def set(module: str, package_id: str, value: Any, ttl: int = config.CACHE_TTL) -> None:
    _cache.set(_key(module, package_id), value, expire=ttl)
    logger.debug(f"Cache SET  [{module}] {package_id} TTL={ttl}s")


def delete(module: str, package_id: str) -> None:
    _cache.delete(_key(module, package_id))


def clear_app(package_id: str) -> None:
    for m in ["full", "meta", "reviews", "sentiment", "clusters", "market"]:
        delete(m, package_id)
    logger.info(f"Cache cleared for {package_id}")
