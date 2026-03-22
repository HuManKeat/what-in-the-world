import asyncio
import logging
from datetime import datetime, timezone

from app.analyzer import analyze_category
from app.fetcher import fetch_all_news
from app.store import TrendStore

log = logging.getLogger(__name__)

async def refresh_all_trends(store: TrendStore, concern: str = ""):
    log.info("Starting trend refresh…")
    try:
        news = await fetch_all_news()
    except Exception as e:
        log.error("News fetch failed: %s", e)
        return

    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    timestamp = datetime.now(timezone.utc).isoformat()
    partial = {
        "date": date,
        "refreshed_at": timestamp,
        "world": [],
        "singapore": [],
        "status": {"world": "loading", "singapore": "loading"},
    }
    store.save(date, partial)

    async def analyze_and_save(category, articles):
        trends = await analyze_category(articles, category, concern, store)
        partial[category] = trends
        partial["status"][category] = "done"
        store.save(date, partial)

    await asyncio.gather(
        analyze_and_save("world", news["world"]),
        analyze_and_save("singapore", news["singapore"]),
    )

    # await analyzer for both categories, then generate the summary for all trends
    all_trends = (partial["world"] or []) + (partial["singapore"] or [])
    store.save(date, partial)

    log.info("Refresh complete for %s", date)
