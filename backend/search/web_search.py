# DRISHTI Search Engine — Multi-source, parallel, lightning fast
# Zero API keys. Beats Perplexity by hitting more sources simultaneously.
#
# Architecture:
#   Layer 1 — 4 parallel search engines (DDG, Brave, Bing, Wikipedia)
#   Layer 2 — Simultaneous page fetching with smart content extraction
#   Layer 3 — Live status callbacks so UI shows real-time progress
#   Layer 4 — Intelligent context building + source deduplication
#   Layer 5 — Prompt synthesis (normal / deep)

import httpx
import asyncio
import re
import json
from bs4 import BeautifulSoup
from typing import List, Dict, Optional, Callable
from urllib.parse import quote_plus, urlparse

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 1: Search engines (zero API key)
# ═══════════════════════════════════════════════════════════════════════════════

async def _duckduckgo(query: str, n: int = 6) -> List[Dict]:
    url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
    results = []
    try:
        async with httpx.AsyncClient(headers=HEADERS, timeout=8, follow_redirects=True) as c:
            r = await c.get(url)
            soup = BeautifulSoup(r.text, "html.parser")
            for el in soup.select(".result")[:n]:
                t = el.select_one(".result__title")
                u = el.select_one(".result__url")
                s = el.select_one(".result__snippet")
                if t and u:
                    raw_url = u.get_text(strip=True)
                    if not raw_url.startswith("http"):
                        raw_url = "https://" + raw_url
                    results.append({
                        "title": t.get_text(strip=True),
                        "url": raw_url,
                        "snippet": s.get_text(strip=True) if s else "",
                        "source": "DuckDuckGo",
                    })
    except Exception as e:
        print(f"[DDG] {e}")
    return results


async def _brave(query: str, n: int = 6) -> List[Dict]:
    url = f"https://search.brave.com/search?q={quote_plus(query)}&source=web"
    results = []
    try:
        async with httpx.AsyncClient(headers=HEADERS, timeout=8, follow_redirects=True) as c:
            r = await c.get(url)
            soup = BeautifulSoup(r.text, "html.parser")
            for el in soup.select(".snippet")[:n]:
                t = el.select_one(".snippet-title") or el.select_one("a")
                u = el.select_one("a")
                s = el.select_one(".snippet-description") or el.select_one("p")
                href = u.get("href", "") if u else ""
                if href and href.startswith("http") and t:
                    results.append({
                        "title": t.get_text(strip=True),
                        "url": href,
                        "snippet": s.get_text(strip=True) if s else "",
                        "source": "Brave",
                    })
    except Exception as e:
        print(f"[Brave] {e}")
    return results


async def _bing(query: str, n: int = 6) -> List[Dict]:
    url = f"https://www.bing.com/search?q={quote_plus(query)}"
    results = []
    try:
        async with httpx.AsyncClient(headers=HEADERS, timeout=8, follow_redirects=True) as c:
            r = await c.get(url)
            soup = BeautifulSoup(r.text, "html.parser")
            for el in soup.select("li.b_algo")[:n]:
                t = el.select_one("h2 a")
                s = el.select_one(".b_caption p")
                if t and t.get("href", "").startswith("http"):
                    results.append({
                        "title": t.get_text(strip=True),
                        "url": t["href"],
                        "snippet": s.get_text(strip=True) if s else "",
                        "source": "Bing",
                    })
    except Exception as e:
        print(f"[Bing] {e}")
    return results


async def _wikipedia(query: str, n: int = 3) -> List[Dict]:
    api = "https://en.wikipedia.org/w/api.php"
    params = {"action": "query", "list": "search", "srsearch": query,
              "srlimit": str(n), "format": "json"}
    results = []
    try:
        async with httpx.AsyncClient(headers=HEADERS, timeout=8) as c:
            r = await c.get(api, params=params)
            for item in r.json().get("query", {}).get("search", []):
                title = item["title"]
                snippet = BeautifulSoup(item.get("snippet", ""), "html.parser").get_text()
                results.append({
                    "title": f"Wikipedia: {title}",
                    "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                    "snippet": snippet,
                    "source": "Wikipedia",
                })
    except Exception as e:
        print(f"[Wiki] {e}")
    return results


async def _wikipedia_article(title: str, max_chars: int = 6000) -> str:
    clean = title.replace("Wikipedia: ", "")
    api = "https://en.wikipedia.org/w/api.php"
    params = {"action": "query", "titles": clean, "prop": "extracts",
              "explaintext": "true", "exsectionformat": "plain", "format": "json"}
    try:
        async with httpx.AsyncClient(headers=HEADERS, timeout=10) as c:
            r = await c.get(api, params=params)
            pages = r.json().get("query", {}).get("pages", {})
            for _, p in pages.items():
                text = p.get("extract", "")
                if text:
                    return text[:max_chars]
    except Exception:
        pass
    return ""


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 2: Page content extraction
# ═══════════════════════════════════════════════════════════════════════════════

async def _fetch_page(url: str, max_chars: int = 4000) -> str:
    try:
        async with httpx.AsyncClient(headers=HEADERS, timeout=10,
                                      follow_redirects=True) as c:
            r = await c.get(url)
            if "text/html" not in r.headers.get("content-type", ""):
                return ""
            soup = BeautifulSoup(r.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header",
                              "aside", "iframe", "noscript", "svg", "form"]):
                tag.decompose()
            main = (soup.find("article") or soup.find("main") or
                    soup.find(class_=re.compile(r"content|article|post|entry", re.I)) or
                    soup.find("body"))
            if main:
                text = main.get_text(separator="\n", strip=True)
                text = re.sub(r'\n{3,}', '\n\n', text)
                return text[:max_chars]
    except Exception:
        pass
    return ""


def _domain(url: str) -> str:
    try:
        return urlparse(url).netloc.replace("www.", "")
    except Exception:
        return url


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 3: Query intelligence
# ═══════════════════════════════════════════════════════════════════════════════

def _expand_query(q: str) -> List[str]:
    queries = [q]
    words = q.lower().split()
    if len(words) <= 6 and not any(w in words for w in ["how","why","what","when","where"]):
        queries.append(f"what is {q}")
    if any(w in words for w in ["news","latest","recent","today","current","2025","2026"]):
        clean = re.sub(r'\b(latest|recent|news|today|current)\b', '', q).strip()
        queries.append(f"{clean} latest 2026")
    if any(w in words for w in ["how","why","explain","work"]):
        queries.append(f"{q} explained")
    if " vs " in q.lower() or " or " in q.lower():
        queries.append(f"{q} comparison")
    return queries[:4]


def _is_deep(q: str) -> bool:
    words = q.lower().split()
    deep_triggers = ["deep search","research","comprehensive","detailed","compare",
                     "pros and cons","in depth","thorough","investigate","everything about",
                     "full explanation","analyze","evaluate","implications"]
    return (len(words) > 15 or q.count("?") > 1 or
            any(t in q.lower() for t in deep_triggers) or
            any(w in words for w in ["analyze","evaluate","contrast"]))


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 4: Main search orchestration (with live status callbacks)
# ═══════════════════════════════════════════════════════════════════════════════

async def search_and_gather(
    query: str,
    mode: Optional[str] = None,
    on_status: Optional[Callable[[str], None]] = None,
    on_progress: Optional[Callable[[dict], None]] = None,
) -> Dict:
    """
    Main entry point.
    on_status(msg)  → fires plain text for UI status line
    on_progress(d)  → fires structured {phase, engines, count, ...} for live UI
    """
    emit      = on_status   or (lambda _: None)
    emit_prog = on_progress or (lambda _: None)
    if mode is None:
        mode = "deep" if _is_deep(query) else "normal"
    if mode == "deep":
        return await _deep_search(query, emit, emit_prog)
    return await _normal_search(query, emit, emit_prog)


async def _normal_search(query: str, emit: Callable, emit_prog: Callable) -> Dict:
    emit_prog({"phase": "engines", "engines": ["DuckDuckGo", "Brave", "Bing", "Wikipedia"]})
    emit("🔍 Searching DuckDuckGo, Brave, Bing & Wikipedia simultaneously...")

    ddg, brave, bing, wiki = await asyncio.gather(
        _duckduckgo(query, 5),
        _brave(query, 5),
        _bing(query, 5),
        _wikipedia(query, 3),
    )

    # Merge: Wikipedia first (most reliable), then DDG, Brave, Bing
    seen, merged = set(), []
    for result in wiki + ddg + brave + bing:
        url = result["url"]
        if url not in seen:
            seen.add(url)
            merged.append(result)

    if not merged:
        return {"query": query, "results": [], "context": "No search results found.",
                "sources": [], "mode": "normal"}

    emit_prog({"phase": "sources", "count": len(merged)})
    top = merged[:8]
    emit_prog({"phase": "reading", "count": min(4, len(top))})
    emit(f"📖 Reading top {min(4, len(top))} pages in parallel...")

    fetch_tasks = []
    for r in top[:4]:
        if r["source"] == "Wikipedia":
            fetch_tasks.append(_wikipedia_article(r["title"]))
        else:
            fetch_tasks.append(_fetch_page(r["url"]))

    contents = await asyncio.gather(*fetch_tasks, return_exceptions=True)

    good = len([c for c in contents if isinstance(c, str) and len(c) > 100])
    emit_prog({"phase": "synthesizing", "count": good})
    emit(f"🤖 Synthesizing answer from {len(top)} sources ({good} pages read)...")

    context_parts = []
    for i, (res, content) in enumerate(zip(top, contents)):
        text = content if isinstance(content, str) and len(content) > 100 else res["snippet"]
        if text:
            context_parts.append(
                f"[{i+1}] **{res['title']}** ({_domain(res['url'])})\n"
                f"URL: {res['url']}\n{text}"
            )
    for i, res in enumerate(top[len(contents):], start=len(contents)+1):
        if res["snippet"]:
            context_parts.append(
                f"[{i}] **{res['title']}** ({_domain(res['url'])})\n"
                f"URL: {res['url']}\n{res['snippet']}"
            )

    return {
        "query": query,
        "results": top,
        "context": "\n\n---\n\n".join(context_parts),
        "sources": [{"title": r["title"], "url": r["url"],
                     "domain": _domain(r["url"]), "engine": r["source"]} for r in top],
        "mode": "normal",
        "engines_used": ["DuckDuckGo", "Brave", "Bing", "Wikipedia"],
        "pages_analyzed": good,
        "total_sources": len(top),
    }


async def _deep_search(query: str, emit: Callable, emit_prog: Callable) -> Dict:
    expanded = _expand_query(query)
    emit_prog({"phase": "engines", "engines": ["DuckDuckGo", "Brave", "Bing", "Wikipedia"], "is_deep": True})
    emit(f"🧠 Deep search — {len(expanded)} search angles detected...")

    tasks = []
    for q in expanded:
        tasks += [_duckduckgo(q, 5), _brave(q, 4), _bing(q, 4), _wikipedia(q, 3)]

    emit(f"⚡ Firing {len(tasks)} parallel searches across 4 engines...")
    all_batches = await asyncio.gather(*tasks, return_exceptions=True)

    seen, merged = set(), []
    for batch in all_batches:
        if isinstance(batch, list):
            for r in batch:
                if r["url"] not in seen:
                    seen.add(r["url"])
                    merged.append(r)

    if not merged:
        return {"query": query, "results": [], "context": "No results found.",
                "sources": [], "mode": "deep"}

    emit_prog({"phase": "sources", "count": len(merged)})
    emit_prog({"phase": "reading", "count": min(12, len(merged))})
    emit(f"📄 {len(merged)} unique sources found — reading top 12 pages...")

    top = merged[:12]
    fetch_tasks = []
    for r in top:
        if r["source"] == "Wikipedia":
            fetch_tasks.append(_wikipedia_article(r["title"], max_chars=6000))
        else:
            fetch_tasks.append(_fetch_page(r["url"], max_chars=5000))

    contents = await asyncio.gather(*fetch_tasks, return_exceptions=True)
    good = len([c for c in contents if isinstance(c, str) and len(c) > 200])
    emit_prog({"phase": "synthesizing", "count": good})
    emit(f"📖 Extracted content from {good} pages — building research context...")

    context_parts = []
    for i, (res, content) in enumerate(zip(top, contents)):
        text = content if isinstance(content, str) and len(content) > 200 else res["snippet"]
        if text:
            context_parts.append(
                f"[{i+1}] **{res['title']}** ({_domain(res['url'])})\n"
                f"URL: {res['url']}\n{text}"
            )

    emit(f"🤖 Synthesizing deep research report from {len(context_parts)} sources...")

    return {
        "query": query,
        "expanded_queries": expanded,
        "results": merged,
        "context": "\n\n---\n\n".join(context_parts),
        "sources": [{"title": r["title"], "url": r["url"],
                     "domain": _domain(r["url"]), "engine": r["source"]} for r in merged[:20]],
        "mode": "deep",
        "engines_used": ["DuckDuckGo", "Brave", "Bing", "Wikipedia"],
        "pages_analyzed": good,
        "total_sources": len(merged),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 5: Prompt builders
# ═══════════════════════════════════════════════════════════════════════════════

def build_search_prompt(query: str, search_data: Dict) -> str:
    mode = search_data.get("mode", "normal")
    context = search_data.get("context", "No results found.")
    engines = ", ".join(search_data.get("engines_used", ["web"]))
    pages = search_data.get("pages_analyzed", 0)
    total = search_data.get("total_sources", len(search_data.get("results", [])))

    if mode == "deep":
        expanded = search_data.get("expanded_queries", [query])
        return f"""You are DRISHTI Search — the world's most advanced AI search engine.

## Deep Research Task
**Query:** {query}
**Search angles:** {json.dumps(expanded)}
**Stats:** {total} sources found | {pages} pages fully read | Engines: {engines}

## Source Material
{context}

---

Write a comprehensive research report:
1. **Direct Answer** — answer the question directly in 2-3 sentences first
2. **Detailed Analysis** — thorough breakdown with evidence, cite as [1], [2], etc.
3. **Key Facts** — bullet points of most important findings
4. **Sources** — list all cited sources with URLs

Rules: cite every fact with [N], never hallucinate, note conflicting info."""

    return f"""You are DRISHTI Search — the world's most advanced AI search engine.

**Query:** {query}
**Stats:** {total} sources | {pages} pages read | Engines: {engines}

## Web Results
{context}

---

Give a clear, accurate answer:
- Answer directly first
- Cite sources inline as [1], [2], etc.
- List sources with URLs at the end
- Be concise but complete"""
