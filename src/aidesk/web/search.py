"""Web search with interchangeable backends:
  searxng  a self-hosted SearXNG on 127.0.0.1 (JSON API), falling back to ddgs when it fails or is empty
  ddgs     DuckDuckGo and other engines through the ddgs library (no key)
  tavily   Tavily API (key)
  fixture  canned results for tests
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass

import httpx

from aidesk.config import REPO_ROOT, get_settings
from aidesk.llm.cache import ResponseCache, cache_key

FIXTURES = REPO_ROOT / "data" / "fixtures" / "web.json"
SEARCH_TTL = 6 * 3600


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str

    def as_dict(self) -> dict:
        return asdict(self)


class SearchError(RuntimeError):
    pass


# ddgs queries several engines; any one of them can rate-limit or come back empty, so retry with others.
DDGS_ATTEMPTS = ("auto", "duckduckgo,brave,mojeek", "bing,yahoo,wikipedia")


def _ddgs(query: str, max_results: int) -> list[SearchResult]:
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException

    last_error = ""
    for attempt, backend in enumerate(DDGS_ATTEMPTS):
        if attempt:
            time.sleep(1.0)
        try:
            rows = DDGS(timeout=15).text(query, max_results=max_results, backend=backend) or []
        except DDGSException as err:
            last_error = str(err)
            continue
        except Exception as err:  # noqa: BLE001 - network errors from the engines' HTTP clients
            last_error = f"{type(err).__name__}: {err}"
            continue
        results = [SearchResult(r.get("title", ""), r.get("href", ""), r.get("body", ""))
                   for r in rows if r.get("href")]
        if results:
            return results
    if "no results" in last_error.lower():
        return []
    raise SearchError(f"web search failed after {len(DDGS_ATTEMPTS)} attempts: {last_error}")


def _tavily(query: str, max_results: int) -> list[SearchResult]:
    key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not key:
        raise SearchError("AIDESK_SEARCH=tavily needs TAVILY_API_KEY")
    try:
        resp = httpx.post(
            "https://api.tavily.com/search",
            json={"query": query, "max_results": max_results, "search_depth": "basic"},
            headers={"Authorization": f"Bearer {key}"},
            timeout=20,
        )
        resp.raise_for_status()
    except httpx.HTTPError as err:
        raise SearchError(f"Tavily search failed: {err}") from err
    return [SearchResult(r.get("title", ""), r.get("url", ""), r.get("content", "")[:400])
            for r in resp.json().get("results", []) if r.get("url")]


def _searxng(query: str, max_results: int) -> list[SearchResult]:
    """Query the local SearXNG JSON API. Raises SearchError so web_search can fall back to ddgs."""
    url = get_settings().searxng_url
    try:
        resp = httpx.get(f"{url}/search", params={"q": query, "format": "json", "safesearch": 1},
                         headers={"Accept": "application/json"}, timeout=12)
        resp.raise_for_status()
        rows = resp.json().get("results", [])
    except (httpx.HTTPError, ValueError) as err:
        raise SearchError(f"SearXNG at {url} failed: {err}") from err
    results, seen = [], set()
    for r in rows:
        link = r.get("url", "")
        if not link.startswith(("http://", "https://")) or link in seen:
            continue
        seen.add(link)
        results.append(SearchResult(r.get("title", ""), link, (r.get("content") or "")[:400]))
        if len(results) >= max_results:
            break
    return results


def _searxng_then_ddgs(query: str, max_results: int) -> list[SearchResult]:
    try:
        results = _searxng(query, max_results)
    except SearchError:
        results = []
    return results or _ddgs(query, max_results)


def load_fixtures() -> dict:
    return json.loads(FIXTURES.read_text(encoding="utf-8"))


def _fixture(query: str, max_results: int) -> list[SearchResult]:
    data = load_fixtures()
    words = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored = []
    for i, r in enumerate(data["search"]):
        overlap = len(words & set(r.get("keywords", [])))
        scored.append((-overlap, i, r))
    scored.sort(key=lambda x: (x[0], x[1]))
    return [SearchResult(r["title"], r["url"], r["snippet"]) for _, _, r in scored[:max_results]]


BACKENDS = {"searxng": _searxng_then_ddgs, "ddgs": _ddgs, "tavily": _tavily, "fixture": _fixture}


def web_search(query: str, max_results: int = 5) -> list[SearchResult]:
    query = " ".join((query or "").split())[:300]
    if not query:
        return []
    settings = get_settings()
    backend = settings.search_backend
    if backend not in BACKENDS:
        raise SearchError(f"unknown search backend {backend!r}; use searxng, ddgs, tavily or fixture")
    max_results = max(1, min(max_results, 8))
    cache = ResponseCache(settings.db_path, enabled=backend != "fixture")
    key = cache_key(f"search:{backend}", {"q": query.lower(), "n": max_results})
    hit = cache.get(key, max_age=SEARCH_TTL)
    if hit is not None:
        return [SearchResult(**r) for r in hit]
    results = BACKENDS[backend](query, max_results)
    if results:
        cache.put(key, [r.as_dict() for r in results])
    return results
