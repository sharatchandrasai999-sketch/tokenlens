"""Semantic cache TTL: entries age out, misses stay misses."""

from __future__ import annotations

import time

from tokenlens.cache import SemanticCache


def test_entry_expires_after_ttl():
    cache = SemanticCache(threshold=0.9, ttl_seconds=0.05)
    cache.put("hello world", "answer")
    hit, _, _ = cache.get("hello world")
    assert hit is True
    time.sleep(0.07)
    hit, _, _ = cache.get("hello world")
    assert hit is False


def test_no_ttl_never_expires():
    cache = SemanticCache(threshold=0.9)
    cache.put("hello world", "answer")
    hit, response, _ = cache.get("hello world")
    assert hit is True and response == "answer"


def test_unexpired_entry_still_hits():
    cache = SemanticCache(threshold=0.9, ttl_seconds=60)
    cache.put("hello world", "answer")
    hit, _, _ = cache.get("hello world")
    assert hit is True
