from langchain.tools import tool
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
from dotenv import load_dotenv
import os

load_dotenv()

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query: str) -> str:
    """Search the web for recent and relevant information on a topic . Returns Titles , URL's and snippets."""
    results = tavily_client.search(query=query, max_results=5)

    out = []

    for r in results["results"]:
        out.append(f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}\n")
    
    return "\n-----\n".join(out)


def _extract_with_tavily(url: str) -> str | None:
    """Fetch page text through Tavily, which can read sites that block direct requests."""
    try:
        data = tavily_client.extract(urls=[url], format="text")
    except Exception:
        return None

    for item in data.get("results") or []:
        content = (item.get("raw_content") or "").strip()
        if content:
            return f"Source: {item.get('url') or url}\n\n{content[:4000]}"
    return None


def _extract_with_requests(url: str) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    response = requests.get(url, timeout=15, headers=headers)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "footer", "nav"]):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)[:4000]
    if not text:
        raise ValueError("page had no readable text")
    return f"Source: {url}\n\n{text}"


@tool
def scrape_website(url: str) -> str:
    """Scrape and return clean text content from a given URL for deeper reading.

    If this returns an error, call it again with a different URL. Do not invent page content.
    """
    text = _extract_with_tavily(url)
    if text:
        return text

    try:
        return _extract_with_requests(url)
    except Exception as e:
        return (
            f"Error scraping {url}: {e}. "
            "Try a different URL from the search results. Do not invent page content."
        )
