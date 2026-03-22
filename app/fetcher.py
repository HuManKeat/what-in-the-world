import asyncio
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import httpx
from bs4 import BeautifulSoup

from app.gemini_util import prompt
from app.store import TrendStore

log = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "witw"
    ),
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-US,en;q=0.9",
}
TIMEOUT = 12
DELAY = 1

APNEWS_BASE_URL = "https://apnews.com"
APNEWS_FOCUS = APNEWS_BASE_URL + "/world-news"
STRAITS_TIMES_BASE_URL = "https://www.straitstimes.com"
STRAITS_TIMES_FOCUS = STRAITS_TIMES_BASE_URL + "/breaking-news"

@dataclass
class Article:
    title:     str
    url:       str
    summary:   str = ""
    image_url: Optional[str] = None
    source:    str = "" # "AP" or "ST"

def _parse_ap(html: str) -> list[Article]:
    soup = BeautifulSoup(html, "html.parser")
    articles = []

    # pages use feedcards to list articles
    for card in soup.select("div.PagePromo, article, div.FeedCard"):
        title_el = card.select_one("h3, h2, .PagePromo-title, .CardHeadline")
        if not title_el:
            continue
        title = title_el.get_text(" ", strip=True)
        if not title or len(title) < 10:
            continue
        
        # URL for the article
        link_el = card.select_one("a[href]")
        href = link_el["href"] if link_el else ""
        if not href:
            continue
        url = href if href.startswith("http") else APNEWS_BASE_URL + href

        # use description as summary
        desc_el = card.select_one("p, .PagePromo-description")
        summary = desc_el.get_text(" ", strip=True) if desc_el else ""

        # choose identifying image for the article
        # this is important because we feed the image to gemini for context
        img_el = card.select_one("img[src]")
        image_url = None
        if img_el:
            src = img_el.get("src") or img_el.get("data-src") or ""
            if src and not src.endswith(".svg") and "placeholder" not in src:
                image_url = src

        articles.append(Article(
            title=title, url=url, summary=summary[:400],
            image_url=image_url, source="AP"
        ))

    return articles[:100]


async def fetch_ap_news(client: httpx.AsyncClient) -> list[Article]:
    articles = []
    seen = set()
    try:
        r = await client.get(APNEWS_FOCUS, headers=HEADERS, timeout=TIMEOUT)
        r.raise_for_status()
        for a in _parse_ap(r.text):
            if a.url not in seen:
                seen.add(a.url)
                articles.append(a)
    except Exception as e:
        log.warning("AP fetch failed (%s): %s", APNEWS_FOCUS, e)
    await asyncio.sleep(DELAY)
    log.info("AP News: %d articles", len(articles))
    return articles[:100]

def _parse_st(html: str) -> list[Article]:
    soup = BeautifulSoup(html, "html.parser")
    articles = []
    seen_titles = set()
    now = datetime.now()
    min_date = now - timedelta(days=2)

    """
    ST uses <a data-testid="popular-baseline-card-test-id">
    """
    for link in soup.select('a[data-testid="popular-baseline-card-test-id"]'):
        title_el = link.find('h4', attrs={"data-testid": "heading-test-id"})
        if not title_el:
            continue

        title = title_el.get_text(" ", strip=True)
        if not title or len(title) < 10 or title in seen_titles:
            continue

        seen_titles.add(title)

        # URL for the article
        href = link.get("href", "")
        if not href:
            continue
        url = href if href.startswith("http") else STRAITS_TIMES_BASE_URL + href

        # ST displays relative date e.g. 9 hours ago
        date_str = ""
        date_el = link.find('p', attrs={"data-testid": "paragraph-test-id"})
        if date_el:
            date_str = date_el.get_text(" ", strip=True).lower()
        
        # convert relative date to datetime
        article_date = now
        if date_str:
            m = re.match(r"(\d+)\s+(hour|day)s?\s+ago", date_str)
            if m:
                num, unit = int(m.group(1)), m.group(2)
                if unit == "hour":
                    article_date = now - timedelta(hours=num)
                elif unit == "day":
                    article_date = now - timedelta(days=num)
        
        if article_date < min_date:
            continue
        
        # ST articles have no relevant description
        articles.append(Article(
            title=title, url=url, summary="",
            image_url=None, source="ST"
        ))
        if len(articles) >= 100:
            break
    return articles[:100]

async def fetch_st_news(client: httpx.AsyncClient) -> list[Article]:
    articles = []
    seen = set()

    try:
        r = await client.get(STRAITS_TIMES_FOCUS, headers=HEADERS, timeout=TIMEOUT)
        r.raise_for_status()
        for a in _parse_st(r.text):
            if a.url not in seen:
                seen.add(a.url)
                articles.append(a)

    except Exception as e:
        log.warning("ST fetch failed (%s): %s", STRAITS_TIMES_FOCUS, e)

    await asyncio.sleep(DELAY)
    log.info("Straits Times: %d articles", len(articles))

    return articles[:100]

async def fetch_article_text(client: httpx.AsyncClient, url: str) -> str:
    # use first few paragraphs of article for context to feed to Gemini
    try:
        r = await client.get(url, headers=HEADERS, timeout=TIMEOUT)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        paras = [p.get_text(" ", strip=True) for p in soup.select("article p, div.article-content p, div.body p")]
        text = " ".join(p for p in paras if len(p) > 40)

        return text[:1200]

    except Exception:
        return ""

# we cache what we have fetched to reduce updates
_news_cache = {"world": [], "singapore": []}
_news_cache_date = None

async def fetch_all_news() -> dict[str, list[Article]]:
    """
    Returns {"world": [Article...], "singapore": [Article...]}
    """
    global _news_cache_date

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if _news_cache_date == today and _news_cache["world"] and _news_cache["singapore"]:
        return _news_cache

    async with httpx.AsyncClient(follow_redirects=True) as client:
        ap_articles = await fetch_ap_news(client)
        st_articles = await fetch_st_news(client)

    # mutate in place instead of reassigning
    _news_cache["world"] = ap_articles
    _news_cache["singapore"] = st_articles
    _news_cache_date = today

    return _news_cache

async def refresh_news_cache():
    global _news_cache_date

    async with httpx.AsyncClient(follow_redirects=True) as client:
        ap_articles = await fetch_ap_news(client)
        st_articles = await fetch_st_news(client)

    # mutate in place instead of reassigning
    _news_cache["world"] = ap_articles
    _news_cache["singapore"] = st_articles
    _news_cache_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
