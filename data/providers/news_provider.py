"""RSS/GNews news provider — fetches headlines and extracts tickers.

Uses standard RSS feeds (no API key required).
Returns Polars DataFrame with headline text, date, and extracted ticker mentions.
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Optional

import polars as pl
import requests

logger = logging.getLogger(__name__)

DEFAULT_FEEDS = [
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s=SPY&region=US&lang=en-US",
    "https://news.google.com/rss/topics/CAAqJggKIiBDQkFTRWdvSUwyMHZNRGx6TVdZU0FtVnVHZ0pWVXlnQVAB?hl=en-US",
    "https://www.investing.com/rss/news.rss",
]

NEWS_SCHEMA = {
    "date": pl.Date,
    "title": pl.Utf8,
    "link": pl.Utf8,
    "source_feed": pl.Utf8,
    "extracted_tickers": pl.Utf8,
}


def _empty_frame() -> pl.DataFrame:
    return pl.DataFrame(schema=NEWS_SCHEMA)


def _extract_tickers_from_text(text: str, ticker_set: set[str]) -> list[str]:
    """Extract known ticker symbols from headline text via regex."""
    # Look for uppercase 1-5 letter words that match known tickers
    words = set(re.findall(r"\b[A-Z]{1,5}\b", text))
    matches = sorted(words & ticker_set)
    return matches


def _parse_rss_feed(
    feed_url: str,
    since: datetime,
    ticker_set: set[str],
    session: requests.Session,
) -> list[dict]:
    """Parse a single RSS feed and return list of article dicts."""
    articles: list[dict] = []

    try:
        resp = session.get(feed_url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()

        root = ET.fromstring(resp.content)

        # Handle both RSS 2.0 and Atom
        items = root.findall(".//item") or root.findall(".//{http://www.w3.org/2005/Atom}entry")

        for item in items:
            # Get title
            title_el = item.find("title") or item.find("{http://www.w3.org/2005/Atom}title")
            title = title_el.text.strip() if title_el is not None and title_el.text else ""

            # Get link
            link_el = item.find("link") or item.find("{http://www.w3.org/2005/Atom}link")
            if link_el is not None:
                link = link_el.text or link_el.get("href", "")
            else:
                link = ""

            # Get date
            pub_el = item.find("pubDate") or item.find("{http://www.w3.org/2005/Atom}published")
            if pub_el is not None and pub_el.text:
                try:
                    pub_date = parsedate_to_datetime(pub_el.text)
                except Exception:
                    try:
                        pub_date = datetime.fromisoformat(pub_el.text.replace("Z", "+00:00"))
                    except Exception:
                        pub_date = datetime.now(timezone.utc)
            else:
                pub_date = datetime.now(timezone.utc)

            # Make timezone-aware for comparison
            if pub_date.tzinfo is None:
                pub_date = pub_date.replace(tzinfo=timezone.utc)

            # Filter by date
            if pub_date < since:
                continue

            # Extract tickers
            tickers = _extract_tickers_from_text(title, ticker_set)

            articles.append(
                {
                    "date": pub_date.date(),
                    "title": title,
                    "link": link.strip() if isinstance(link, str) else "",
                    "source_feed": feed_url,
                    "extracted_tickers": ",".join(tickers) if tickers else "",
                }
            )

    except Exception as exc:
        logger.warning("Failed to parse feed %s: %s", feed_url, exc)

    return articles


def fetch_news_rss(
    feeds: Optional[list[str]] = None,
    days_back: int = 7,
    known_tickers: Optional[list[str]] = None,
) -> pl.DataFrame:
    """Fetch news from RSS feeds and extract ticker mentions.

    Parameters
    ----------
    feeds : list[str] | None
        RSS feed URLs. Defaults to Yahoo Finance, Google News, Investing.com.
    days_back : int
        How many days of history to fetch (default 7).
    known_tickers : list[str] | None
        List of ticker symbols for extraction. If None, uses a small default set.

    Returns
    -------
    pl.DataFrame
        Columns: date, title, link, source_feed, extracted_tickers.
    """
    if feeds is None:
        feeds = DEFAULT_FEEDS

    if known_tickers is None:
        known_tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "SPY"]

    ticker_set = set(known_tickers)
    since = datetime.now(timezone.utc) - timedelta(days=days_back)

    session = requests.Session()
    all_articles: list[dict] = []

    for feed_url in feeds:
        articles = _parse_rss_feed(feed_url, since, ticker_set, session)
        all_articles.extend(articles)
        logger.info("Fetched %d articles from %s", len(articles), feed_url)

    session.close()

    if not all_articles:
        return _empty_frame()

    df = pl.DataFrame(all_articles)
    df = df.with_columns(pl.col("date").cast(pl.Date))
    return df.sort("date", descending=True)
