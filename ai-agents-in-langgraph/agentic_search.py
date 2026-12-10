"""Demo: regular search vs. agentic search, for the same weather question.

Human vs. agent needs: traditional search engines (like Google) format results
visually for humans (cards, images, summaries), whereas agentic search tools
return dense, structured data (like JSON) optimized for LLMs to process and
reason over.

Regular search (DuckDuckGo + scraping) returns links. Your code then has to
download a page and dig the text out of the HTML, which is slow and noisy.

Agentic search (Tavily) is built for agents: one call returns the relevant
content already extracted (and, if asked, a short answer), ready to give to an
LLM as a tool result. That is why research_agent.py uses Tavily as its tool.

Run: uv run agentic_search.py
     uv run agentic_search.py --city "London"
"""

import argparse
import json
import os
import re

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from dotenv import load_dotenv
from pygments import formatters, highlight, lexers
from tavily import TavilyClient

# Load TAVILY_API_KEY from .env before creating the Tavily client.
load_dotenv()

client = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))
ddg = DDGS()

# Used if DuckDuckGo rate-limits us, so the scraping part can still run.
FALLBACK_URLS = [
    "https://weather.com/weather/today/l/USCA0987:1:US",
    "https://weather.com/weather/hourbyhour/l/54f9d8baac32496f6b5497b4bf7a277c3e2e6cc5625de69680e6169e7e38e9a8",
]


def section(title: str) -> None:
    print(f"\n{'=' * 50}\n{title}\n{'=' * 50}")


# ==========================================
# Tavily warm-up: a search that also answers
# ==========================================


# include_answer=True makes Tavily write a short answer from the results, so
# one call does both the search and the summary.
def tavily_answer(question: str) -> str:
    return client.search(question, include_answer=True)["answer"]


# ==========================================
# Regular search
# ==========================================


# A regular search engine only gives back links (URLs). Reading them is our job.
def search(query: str, max_results: int = 6) -> list[str]:
    try:
        results = ddg.text(query, max_results=max_results)
        return [r["href"] for r in results]
    except Exception as e:
        print(f"Returning fallback results, DuckDuckGo failed: {e}")
        return FALLBACK_URLS


# Download the page and parse its HTML. This is the slow, fragile part: pages
# can block bots, load content with JavaScript, or change their layout.
def scrape(url: str) -> BeautifulSoup | None:
    # Many sites refuse requests without a browser-like User-Agent.
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=20)
    if response.status_code != 200:
        print(f"Failed to retrieve the webpage (status {response.status_code}).")
        return None
    return BeautifulSoup(response.text, "html.parser")


# Keep only headings and paragraphs, and squeeze whitespace. Even then the text
# is full of menus, ads and other noise an LLM would have to wade through.
def extract_text(soup: BeautifulSoup) -> str:
    texts = [
        tag.get_text(" ", strip=True) for tag in soup.find_all(["h1", "h2", "h3", "p"])
    ]
    return re.sub(r"\s+", " ", "\n".join(texts))


def regular_search(query: str) -> None:
    urls = search(query)
    for url in urls:
        print(url)

    # Take the first result and hope it's a useful page.
    url = urls[0]
    soup = scrape(url)
    if soup is None:
        return

    print(f"\nWebsite: {url}\n")
    print("Raw HTML (first 2000 characters):")
    print(str(soup.body)[:2000])

    print(f"\nExtracted text from {url}:\n")
    print(extract_text(soup))


# ==========================================
# Agentic search
# ==========================================


# Tavily returns the content itself, already cleaned up, instead of a link.
def agentic_search(query: str) -> None:
    result = client.search(query, max_results=1)
    data = result["results"][0]["content"]
    print(data)

    # For weather queries the content is often a Python-style dict (single
    # quotes). Try to turn it into JSON and pretty-print it in colour. The
    # quote swap is a quick hack, so fall back to the raw text if it fails.
    try:
        parsed = json.loads(data.replace("'", '"'))
    except json.JSONDecodeError:
        return
    formatted = json.dumps(parsed, indent=4)
    print(highlight(formatted, lexers.JsonLexer(), formatters.TerminalFormatter()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--city", default="San Francisco", help="city to check")
    args = parser.parse_args()

    # The same question goes to both kinds of search. "weather.com" nudges
    # the regular search engine towards a weather site.
    query = f"""
        what is the current weather in {args.city}?
        Should I travel there today?
        "weather.com"
    """

    section("Tavily answer")
    print(tavily_answer("What is in Nvidia's new Blackwell GPU?"))

    section("Regular search (DuckDuckGo + scraping)")
    regular_search(query)

    section("Agentic search (Tavily)")
    agentic_search(query)
