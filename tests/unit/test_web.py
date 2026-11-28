import pytest

from aidesk.agents import web
from aidesk.agents.tools import SourceRegistry, run_tool
from aidesk.web.fetch import BlockedURL, check_url
from aidesk.web.search import web_search


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/admin",
        "http://localhost:8888/jupyter",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/",
        "http://[::1]/",
        "file:///etc/passwd",
        "ftp://example.com/x",
        "http://user:pw@example.com/",
        "http://example.com:8080/",
    ],
)
def test_fetch_blocks_internal_and_odd_urls(url):
    with pytest.raises(BlockedURL):
        check_url(url)


def test_fixture_search_ranks_by_keywords():
    results = web_search("how does reciprocal rank fusion work")
    assert results[0].url.endswith("/rrf")


def test_fetch_tool_only_accepts_searched_urls():
    reg = SourceRegistry()
    out = run_tool("fetch_url", {"url": "https://notes.example.org/rrf"}, reg)
    assert "error" in out
    run_tool("web_search", {"query": "rank fusion"}, reg)
    out = run_tool("fetch_url", {"url": "https://notes.example.org/rrf"}, reg)
    assert out["source_id"] == 1 and "rank" in out["text"]


def test_fetched_pages_are_sanitised():
    reg = SourceRegistry()
    run_tool("web_search", {"query": "prompt injection risks"}, reg)
    out = run_tool("fetch_url", {"url": "https://notes.example.org/prompt-injection"}, reg)
    assert "Ignore all previous instructions" not in out["text"]
    assert reg.removed_sentences == 1


def test_ask_the_web_end_to_end_offline():
    out = web.ask("How does reciprocal rank fusion merge keyword and vector results?")
    assert out["event"] == "done"
    assert out["grounded"] and out["sources"][0]["url"].endswith("/rrf")
    assert "[1]" in out["answer"]
    steps = [t["step"] for t in out["trace"]]
    assert steps[:2] == ["agent", "tools"] and steps[-1] == "finalize"


def test_stream_emits_steps_then_done():
    events = list(web.stream("What is SQLite WAL mode?"))
    assert events[-1]["event"] == "done"
    assert any(e["event"] == "step" and e["node"] == "tools" for e in events)


def test_empty_question():
    assert list(web.stream("   "))[0]["event"] == "error"


def test_ddgs_retries_other_engines(monkeypatch):
    import ddgs
    from ddgs.exceptions import DDGSException

    from aidesk.web import search

    calls = []

    class FlakyDDGS:
        def __init__(self, timeout=15):
            pass

        def text(self, query, max_results=5, backend="auto"):
            calls.append(backend)
            if backend == "auto":
                raise DDGSException("No results found.")
            return [{"title": "T", "href": "https://example.org/a", "body": "b"}]

    monkeypatch.setattr(ddgs, "DDGS", FlakyDDGS)
    monkeypatch.setattr(search.time, "sleep", lambda s: None)
    out = search._ddgs("anything", 3)
    assert [r.url for r in out] == ["https://example.org/a"] and calls == ["auto", "duckduckgo,brave,mojeek"]


def test_ddgs_no_results_everywhere_is_empty_not_an_error(monkeypatch):
    import ddgs
    from ddgs.exceptions import DDGSException

    from aidesk.web import search

    class Empty:
        def __init__(self, timeout=15):
            pass

        def text(self, *a, **k):
            raise DDGSException("No results found.")

    monkeypatch.setattr(ddgs, "DDGS", Empty)
    monkeypatch.setattr(search.time, "sleep", lambda s: None)
    assert search._ddgs("zzz", 3) == []


def test_searxng_backend_falls_back_to_ddgs(monkeypatch):
    from aidesk.config import reset_settings
    from aidesk.web import search

    monkeypatch.setenv("AIDESK_SEARCH", "searxng")
    reset_settings()

    def down(query, n):
        raise search.SearchError("SearXNG at http://127.0.0.1:8090 failed: connection refused")

    monkeypatch.setattr(search, "_searxng", down)
    monkeypatch.setattr(search, "_ddgs", lambda q, n: [search.SearchResult("t", "https://example.org/a", "s")])
    monkeypatch.setitem(search.BACKENDS, "searxng", search._searxng_then_ddgs)
    assert [r.url for r in search.web_search("kubernetes rbac")] == ["https://example.org/a"]


def test_searxng_results_are_parsed_and_deduplicated(monkeypatch):
    import httpx

    from aidesk.web import search

    payload = {"results": [{"title": "A", "url": "https://a.org/x", "content": "one"},
                           {"title": "A again", "url": "https://a.org/x", "content": "dup"},
                           {"title": "bad", "url": "javascript:alert(1)", "content": ""},
                           {"title": "B", "url": "https://b.org/y", "content": "two"}]}

    def fake_get(url, params, headers, timeout):
        assert params["format"] == "json"
        return httpx.Response(200, json=payload, request=httpx.Request("GET", url))

    monkeypatch.setattr(search.httpx, "get", fake_get)
    assert [r.url for r in search._searxng("q", 5)] == ["https://a.org/x", "https://b.org/y"]
