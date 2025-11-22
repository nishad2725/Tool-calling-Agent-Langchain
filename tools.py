from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.tools import tool
from datetime import datetime

# DuckDuckGo search tool (uses `ddgs` package at runtime)
search = DuckDuckGoSearchRun()
# `tool` expects either (name, callable, ...) or a callable first; pass name and callable.
search_tool = tool(
    "search",
    search.run,
    description="Search the web for information",
    infer_schema=False,
)

# Wikipedia lookup tool (wraps WikipediaAPIWrapper)
wiki = WikipediaAPIWrapper()
wiki_tool = tool("wiki", wiki.run, description="Lookup short summaries from Wikipedia", infer_schema=False)


# Simple save tool that writes text to a timestamped file and returns the path
def _save_text(content: str, filename: str | None = None) -> str:
    """Save `content` to `filename` (or timestamped file) and return the filename."""
    if filename is None:
        filename = f"research_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(content)
    return filename

save_tool = tool("save", _save_text, description="Save text content to a file and return the filename", infer_schema=False)

# Simple callable wrappers (plain functions with basic type hints) for use with
# agent factories that inspect callables' signatures. These wrappers delegate to
# the underlying tool implementations but avoid exposing complex third-party
# type hints into the agent creation path.
def search_callable(query: str) -> str:
    """Perform a DuckDuckGo search for `query` and return results as text."""
    return search.run(query)


def wiki_callable(query: str) -> str:
    """Lookup a short summary from Wikipedia for `query`."""
    return wiki.run(query)


def save_callable(content: str, filename: str | None = None) -> str:
    """Save `content` to `filename` (or timestamped file) and return the filename."""
    return _save_text(content, filename)