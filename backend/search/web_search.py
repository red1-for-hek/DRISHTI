# DRISHTI Web Search Engine
# Perplexity-style search with NO API KEYS
# Uses DuckDuckGo HTML scraping + content extraction + AI synthesis

import httpx
import asyncio
from bs4 import BeautifulSoup
from typing import List, Dict
import re

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
}

async def duckduckgo_search(query: str, max_results: int = 5) -> List[Dict]:
    """
    Search DuckDuckGo without any API key.
    Returns list of {title, url, snippet}
    """
    search_url = f"https://html.duckduckgo.com/html/?q={query.replace(' ', '+')}"
    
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
                    results.append({
                        "title": title_el.get_text(strip=True),
                        "url": url_el.get_text(strip=True),
                        "snippet": snippet_el.get_text(strip=True) if snippet_el else ""
                    })
    except Exception as e:
        print(f"Search error: {e}")
    
    return results


async def fetch_page_content(url: str, max_chars: int = 3000) -> str:
    """Fetch and clean main text content from a webpage."""
    try:
        async with httpx.AsyncClient(headers=HEADERS, timeout=10, follow_redirects=True) as client:
            resp = await client.get(url)
            soup = BeautifulSoup(resp.text, "html.parser")
            
            # Remove noise
            for tag in soup(["script", "style", "nav", "footer", "header", "aside", "ads"]):
                tag.decompose()
            
            # Get main content
            main = soup.find("main") or soup.find("article") or soup.find("body")
            if main:
                text = main.get_text(separator="\n", strip=True)
                # Clean up excessive whitespace
                text = re.sub(r'\n{3,}', '\n\n', text)
                return text[:max_chars]
    except Exception:
        pass
    return ""


async def search_and_gather(query: str) -> Dict:
    """
    Full Perplexity-style search pipeline:
    1. Get search results
    2. Fetch top pages content  
    3. Return structured data for AI to synthesize
    """
    # Get search results
    results = await duckduckgo_search(query, max_results=5)
    
    if not results:
        return {"query": query, "results": [], "context": "No search results found."}
    
    # Fetch content from top 3 pages in parallel
    fetch_tasks = [fetch_page_content(r["url"]) for r in results[:3]]
    page_contents = await asyncio.gather(*fetch_tasks, return_exceptions=True)
    
    # Build context for AI
    context_parts = []
    for i, (result, content) in enumerate(zip(results, page_contents)):
        if isinstance(content, str) and content:
            context_parts.append(
                f"[Source {i+1}] {result['title']}\nURL: {result['url']}\n{content}\n"
            )
        else:
            context_parts.append(
                f"[Source {i+1}] {result['title']}\nURL: {result['url']}\n{result['snippet']}\n"
            )
    
    return {
        "query": query,
        "results": results,
        "context": "\n---\n".join(context_parts),
        "sources": [{"title": r["title"], "url": r["url"]} for r in results]
    }


def build_search_prompt(query: str, search_data: Dict) -> str:
    """Build the prompt that tells the AI to synthesize search results."""
    return f"""You are DRISHTI Search, an advanced AI search engine better than Perplexity.
A user searched for: "{query}"

Here is the real-time web content I found:
---
{search_data['context']}
---

Based on these sources, provide a comprehensive, accurate answer. 
- Synthesize information from multiple sources
- Cite sources using [Source 1], [Source 2] etc.
- If information is conflicting, note it
- Be thorough but organized with headers if needed
- At the end, list the sources as clickable references

User query: {query}"""
