# DRISHTI Smart Search Engine (drishti-smart-x1-search)
# Advanced search system with two modes:
#   1. NORMAL SEARCH — quick real-time answers for simple questions
#   2. DEEP SEARCH   — multi-step research with query expansion, cross-referencing,
#                       Wikipedia enrichment, fact verification, and comprehensive synthesis
# Zero API keys. Uses DuckDuckGo + Wikipedia + direct page scraping.

import httpx
import asyncio
from bs4 import BeautifulSoup
from typing import List, Dict, Optional
from urllib.parse import quote_plus
import re
import json

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
}

# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 1: Search providers (all zero-API-key)
# ═══════════════════════════════════════════════════════════════════════════════

async def duckduckgo_search(query: str, max_results: int = 5) -> List[Dict]:
    """Search DuckDuckGo via HTML scraping — no API key."""
    search_url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
    results = []
    try:
        async with httpx.AsyncClient(headers=HEADERS, timeout=10) as client:
            resp = await client.get(search_url)
            soup = BeautifulSoup(resp.text, "html.parser")
            for result in soup.select(".result")[:max_results]:
                title_el = result.select_one(".result__title")
                url_el = result.select_one(".result__url")
                snippet_el = result.select_one(".result__snippet")
                if title_el and url_el:
                    url_text = url_el.get_text(strip=True)
                    if not url_text.startswith("http"):
                        url_text = "https://" + url_text
                    results.append({
                        "title": title_el.get_text(strip=True),
                        "url": url_text,
                        "snippet": snippet_el.get_text(strip=True) if snippet_el else "",
                        "provider": "duckduckgo",
                    })
    except Exception as e:
        print(f"DDG error: {e}")
    return results


async def wikipedia_search(query: str, max_results: int = 3) -> List[Dict]:
    """Search Wikipedia API — structured knowledge, no API key needed."""
    api_url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": str(max_results),
        "format": "json",
    }
    results = []
    try:
        async with httpx.AsyncClient(headers=HEADERS, timeout=10) as client:
            resp = await client.get(api_url, params=params)
            data = resp.json()
            for item in data.get("query", {}).get("search", []):
                title = item["title"]
                snippet = BeautifulSoup(item.get("snippet", ""), "html.parser").get_text()
                results.append({
                    "title": f"Wikipedia: {title}",
                    "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                    "snippet": snippet,
                    "provider": "wikipedia",
                })
    except Exception as e:
        print(f"Wikipedia search error: {e}")
    return results


async def wikipedia_article(title: str, max_chars: int = 5000) -> str:
    """Fetch full Wikipedia article text — high-quality structured knowledge."""
    api_url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "titles": title,
        "prop": "extracts",
        "explaintext": "true",
        "exsectionformat": "plain",
        "format": "json",
    }
    try:
        async with httpx.AsyncClient(headers=HEADERS, timeout=15) as client:
            resp = await client.get(api_url, params=params)
            pages = resp.json().get("query", {}).get("pages", {})
            for pid, pdata in pages.items():
                text = pdata.get("extract", "")
                if text:
                    return text[:max_chars]
    except Exception:
        pass
    return ""


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 2: Content extraction
# ═══════════════════════════════════════════════════════════════════════════════

async def fetch_page_content(url: str, max_chars: int = 4000) -> str:
    """Fetch and extract clean text from any webpage."""
    try:
        async with httpx.AsyncClient(headers=HEADERS, timeout=12, follow_redirects=True) as client:
            resp = await client.get(url)
            soup = BeautifulSoup(resp.text, "html.parser")

            # Remove noise elements
            for tag in soup(["script", "style", "nav", "footer", "header", "aside",
                             "ads", "iframe", "noscript", "svg"]):
                tag.decompose()

            # Try specific content selectors first
            main = (
                soup.find("article") or
                soup.find("main") or
                soup.find("div", class_=re.compile(r"content|article|post|entry")) or
                soup.find("body")
            )
            if main:
                text = main.get_text(separator="\n", strip=True)
                text = re.sub(r'\n{3,}', '\n\n', text)
                return text[:max_chars]
    except Exception:
        pass
    return ""


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 3: Query intelligence
# ═══════════════════════════════════════════════════════════════════════════════

def expand_query(original_query: str) -> List[str]:
    """Generate multiple search queries from one question for broader coverage.
    Used by DEEP SEARCH to find information from different angles."""
    queries = [original_query]

    # Extract key entities/topics
    words = original_query.lower().split()

    # Add a "what is" variant for entity queries
    if len(words) <= 6 and not any(w in words for w in ["how", "why", "what", "when", "where"]):
        queries.append(f"what is {original_query}")

    # Add a "latest" variant for current-events queries
    if any(w in words for w in ["news", "latest", "recent", "today", "current", "2025", "2026"]):
        clean = re.sub(r'\b(latest|recent|news|today|current)\b', '', original_query).strip()
        queries.append(f"{clean} latest news 2026")

    # Add "explained" variant for complex topics
    if any(w in words for w in ["how", "why", "explain", "work"]):
        queries.append(f"{original_query} explained simply")

    # Add comparison variant
    if " vs " in original_query.lower() or " or " in original_query.lower():
        queries.append(f"{original_query} comparison pros cons")

    return queries[:4]  # Max 4 expanded queries


def classify_search_complexity(query: str) -> str:
    """Decide if a query needs normal or deep search."""
    words = query.lower().split()

    # Deep search indicators
    deep_indicators = [
        "deep search", "research", "comprehensive", "detailed analysis",
        "compare", "pros and cons", "in depth", "thorough", "investigate",
        "everything about", "full explanation",
    ]
    for indicator in deep_indicators:
        if indicator in query.lower():
            return "deep"

    # Complex queries (multi-part, long, analytical)
    if len(words) > 15:
        return "deep"
    if query.count("?") > 1:
        return "deep"
    if any(w in words for w in ["analyze", "evaluate", "contrast", "implications"]):
        return "deep"

    return "normal"


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 4: NORMAL SEARCH — quick results for simple questions
# ═══════════════════════════════════════════════════════════════════════════════

async def search_and_gather(query: str, mode: Optional[str] = None) -> Dict:
    """
    Main search entry point.
    mode: "normal" | "deep" | None (auto-detect)
    """
    if mode is None:
        mode = classify_search_complexity(query)

    if mode == "deep":
        return await deep_search(query)
    return await normal_search(query)


async def normal_search(query: str) -> Dict:
    """Quick search — DuckDuckGo + top 3 page fetches. Fast and simple."""
    # Search DuckDuckGo + Wikipedia in parallel
    ddg_task = duckduckgo_search(query, max_results=5)
    wiki_task = wikipedia_search(query, max_results=2)
    ddg_results, wiki_results = await asyncio.gather(ddg_task, wiki_task)

    all_results = wiki_results + ddg_results  # Wikipedia first for reliability
    if not all_results:
        return {"query": query, "results": [], "context": "No search results found.",
                "sources": [], "mode": "normal"}

    # Deduplicate by URL
    seen_urls = set()
    unique = []
    for r in all_results:
        if r["url"] not in seen_urls:
            seen_urls.add(r["url"])
            unique.append(r)
    all_results = unique[:7]

    # Fetch top 3 page contents in parallel
    fetch_tasks = [fetch_page_content(r["url"]) for r in all_results[:3]]
    page_contents = await asyncio.gather(*fetch_tasks, return_exceptions=True)

    context_parts = []
    for i, (result, content) in enumerate(zip(all_results, page_contents)):
        content_text = content if isinstance(content, str) and content else result["snippet"]
        context_parts.append(
            f"[Source {i+1}] {result['title']}\nURL: {result['url']}\n{content_text}\n"
        )
    # Add remaining results as snippets
    for i, result in enumerate(all_results[3:], start=len(page_contents) + 1):
        if result["snippet"]:
            context_parts.append(
                f"[Source {i}] {result['title']}\nURL: {result['url']}\n{result['snippet']}\n"
            )

    return {
        "query": query,
        "results": all_results,
        "context": "\n---\n".join(context_parts),
        "sources": [{"title": r["title"], "url": r["url"]} for r in all_results],
        "mode": "normal",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 5: DEEP SEARCH — multi-step research pipeline
# ═══════════════════════════════════════════════════════════════════════════════

async def deep_search(query: str) -> Dict:
    """
    Deep search pipeline — like Perplexity Pro / ChatGPT Deep Research:
    1. Expand query into multiple search angles
    2. Search DuckDuckGo + Wikipedia for ALL expanded queries in parallel
    3. Fetch content from ALL unique pages (up to 10)
    4. Fetch full Wikipedia articles for key topics
    5. Cross-reference and deduplicate information
    6. Build rich, structured context for AI synthesis
    """
    # Step 1: Expand query
    expanded_queries = expand_query(query)

    # Step 2: Search all queries in parallel
    search_tasks = []
    for q in expanded_queries:
        search_tasks.append(duckduckgo_search(q, max_results=5))
        search_tasks.append(wikipedia_search(q, max_results=2))
    all_search_results = await asyncio.gather(*search_tasks, return_exceptions=True)

    # Flatten and deduplicate
    seen_urls = set()
    unique_results = []
    for batch in all_search_results:
        if isinstance(batch, list):
            for r in batch:
                if r["url"] not in seen_urls:
                    seen_urls.add(r["url"])
                    unique_results.append(r)

    if not unique_results:
        return {"query": query, "results": [], "context": "No search results found.",
                "sources": [], "mode": "deep"}

    # Step 3: Fetch content from top 10 pages in parallel
    top_pages = unique_results[:10]
    fetch_tasks = [fetch_page_content(r["url"], max_chars=5000) for r in top_pages]
    page_contents = await asyncio.gather(*fetch_tasks, return_exceptions=True)

    # Step 4: Fetch full Wikipedia articles for wiki results
    wiki_articles = []
    for r in unique_results:
        if r.get("provider") == "wikipedia" and len(wiki_articles) < 3:
            # Extract title from "Wikipedia: Title"
            title = r["title"].replace("Wikipedia: ", "")
            wiki_articles.append(wikipedia_article(title, max_chars=6000))
    if wiki_articles:
        wiki_texts = await asyncio.gather(*wiki_articles, return_exceptions=True)
    else:
        wiki_texts = []

    # Step 5: Build comprehensive context
    context_parts = []

    # Add Wikipedia articles first (most reliable)
    for i, text in enumerate(wiki_texts):
        if isinstance(text, str) and text:
            wiki_r = [r for r in unique_results if r.get("provider") == "wikipedia"][i]
            context_parts.append(
                f"[Wikipedia — {wiki_r['title']}]\n{text}\n"
            )

    # Add web page contents
    for i, (result, content) in enumerate(zip(top_pages, page_contents)):
        if result.get("provider") == "wikipedia":
            continue  # Already added full article above
        content_text = content if isinstance(content, str) and content else result["snippet"]
        if content_text:
            context_parts.append(
                f"[Source {i+1}] {result['title']}\nURL: {result['url']}\n{content_text}\n"
            )

    return {
        "query": query,
        "expanded_queries": expanded_queries,
        "results": unique_results,
        "context": "\n---\n".join(context_parts),
        "sources": [{"title": r["title"], "url": r["url"]} for r in unique_results[:15]],
        "mode": "deep",
        "pages_analyzed": len([c for c in page_contents if isinstance(c, str) and c]),
        "total_sources": len(unique_results),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 6: Prompt builders for AI synthesis
# ═══════════════════════════════════════════════════════════════════════════════

def build_search_prompt(query: str, search_data: Dict) -> str:
    """Build the prompt for the search model to synthesize results."""
    mode = search_data.get("mode", "normal")

    if mode == "deep":
        return _build_deep_search_prompt(query, search_data)
    return _build_normal_search_prompt(query, search_data)


def _build_normal_search_prompt(query: str, search_data: Dict) -> str:
    return f"""You are DRISHTI Search — the most advanced AI search engine, better than Google and Perplexity.
A user searched for: "{query}"

Here is real-time web content I found:
---
{search_data['context']}
---

Provide a clear, accurate answer:
- Synthesize information from multiple sources
- Cite sources as [Source 1], [Source 2] etc.
- If information conflicts, note it
- Be concise but thorough
- List sources at the end

User query: {query}"""


def _build_deep_search_prompt(query: str, search_data: Dict) -> str:
    expanded = search_data.get("expanded_queries", [])
    pages = search_data.get("pages_analyzed", 0)
    total = search_data.get("total_sources", 0)

    return f"""You are DRISHTI Deep Search — the most advanced AI research engine in the world.
You are conducting a DEEP RESEARCH analysis. Be extremely thorough.

## Research Task
User query: "{query}"

## Research Process
I searched from {len(expanded)} angles: {json.dumps(expanded)}
I found {total} unique sources and analyzed {pages} full web pages.

## Source Material
---
{search_data['context']}
---

## Your Task
Write a comprehensive, well-structured research report:

1. **Executive Summary** — Answer the question directly in 2-3 sentences
2. **Detailed Analysis** — Break down every aspect with evidence from sources
3. **Key Findings** — Bullet points of the most important facts
4. **Conflicting Information** — Note any disagreements between sources
5. **Sources** — List all sources cited

Rules:
- Cite every claim with [Source N] or [Wikipedia — Title]
- Be objective and analytical
- Use headers and structure
- If the evidence is insufficient, say so
- Never make up information

User query: {query}"""
