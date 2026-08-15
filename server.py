"""MCP Python SDK server for the Round 2 experiment lab.

The experiment keeps the transport fixed at local stdio and changes the
capability parameters sent by the Client. This makes the comparison about
MCP Tool, Resource, and Prompt behavior rather than about network setup.
"""

from __future__ import annotations

import json
from pathlib import Path

from mcp.server import MCPServer


PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "books.json"


def load_books() -> list[dict]:
    """Load the deterministic experiment catalog."""
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


mcp = MCPServer(
    "Campus Library Experiment Server",
    instructions="Use the exposed capabilities to evaluate configurable library retrieval.",
)


@mcp.tool()
def search_books(
    title: str = "",
    author: str = "",
    genre: str = "",
    published_year: str = "",
    match_mode: str = "contains",
    case_sensitive: bool = False,
    limit: int = 5,
    available_only: bool = False,
) -> dict:
    """Search the catalog using explicit, experiment-friendly parameters.

    Parameters are intentionally visible in the MCP input schema so the
    notebook can compare different configurations through the protocol.
    """
    if match_mode not in {"contains", "exact"}:
        return {
            "error": "match_mode must be either 'contains' or 'exact'.",
            "query": title,
        }
    if limit < 1 or limit > 20:
        return {
            "error": "limit must be between 1 and 20.",
            "query": title,
        }

    query = title.strip()
    author_query = author.strip()
    genre_query = genre.strip()
    year_query = published_year.strip()
    if not any((query, author_query, genre_query, year_query)):
        return {
            "error": "Provide at least one search filter: title, author, genre, or published_year.",
            "filters": {},
        }
    parsed_year: int | None = None
    if year_query:
        try:
            parsed_year = int(year_query)
        except ValueError:
            return {
                "error": "published_year must be a numeric year.",
                "published_year": published_year,
            }
    books = load_books()

    def normalize(value: str) -> str:
        return value if case_sensitive else value.casefold()

    normalized_query = normalize(query)
    matches: list[dict] = []
    for book in books:
        if available_only and book["available_copies"] <= 0:
            continue
        normalized_title = normalize(book["title"])
        normalized_author = normalize(author_query)
        normalized_genre = normalize(genre_query)
        matched = True
        if query:
            title_match = (
                normalized_title == normalized_query
                if match_mode == "exact"
                else normalized_query in normalized_title
            )
            matched = matched and title_match
        if author_query:
            matched = matched and normalized_author in normalize(book["author"])
        if genre_query:
            matched = matched and normalized_genre == normalize(book["genre"])
        if parsed_year is not None:
            matched = matched and book["published_year"] == parsed_year
        if matched:
            matches.append(book)

    return {
        "query": query,
        "author": author_query,
        "genre": genre_query,
        "published_year": year_query,
        "match_mode": match_mode,
        "case_sensitive": case_sensitive,
        "available_only": available_only,
        "limit": limit,
        "total_matches": len(matches),
        "returned_count": min(len(matches), limit),
        "books": matches[:limit],
    }


@mcp.resource("library://books/{book_id}")
def get_book_details(book_id: str) -> str:
    """Read one structured book record through a URI template."""
    normalized_id = book_id.strip().upper()
    book = next((item for item in load_books() if item["id"] == normalized_id), None)
    if book is None:
        return json.dumps(
            {"error": f"Book '{normalized_id}' was not found.", "book_id": normalized_id},
            ensure_ascii=False,
        )
    return json.dumps(book, indent=2, ensure_ascii=False)


@mcp.prompt()
def recommend_books(
    genre: str = "",
    author: str = "",
    published_year: str = "",
    max_items: str = "3",
    tone: str = "concise",
) -> str:
    """Create a reusable recommendation instruction with visible parameters."""
    try:
        item_count = int(max_items)
    except (TypeError, ValueError):
        item_count = 3
    if item_count < 1 or item_count > 10:
        item_count = 3
    if tone not in {"concise", "detailed"}:
        tone = "concise"
    filters: list[str] = []
    if genre.strip():
        filters.append(f"the {genre.strip()} genre")
    if author.strip():
        filters.append(f"books by {author.strip()}")
    if published_year.strip():
        filters.append(f"books published in {published_year.strip()}")
    if not filters:
        return "Please provide at least one recommendation filter: genre, author, or published_year."
    return (
        "You are a helpful campus librarian. "
        f"Recommend up to {item_count} books matching "
        f"{', '.join(filters)} from the library catalog. "
        f"Use a {tone} explanation and mention availability for every recommendation."
    )
