import asyncio
import base64
import imghdr
import json
import logging
import os
import re
from io import BytesIO
from pathlib import Path
from datetime import datetime, timezone

import difflib
import httpx
from google import genai
from PIL import Image

from app.fetcher import Article
from app.gemini_util import prompt
from app.localization import CLUSTER_PROMPT, OPINION_PROMPT, FALLBACK_CLUSTER_MSG, FALLBACK_OPINION_MSG
from app.store import TrendStore

log = logging.getLogger(__name__)

MAX_IMAGE_BYTES  = 300_000
MAX_ARTICLES_PER_TREND = 4
HEADERS = {"User-Agent": "witw"}
TIMEOUT = 15  # for Gemini and image fetch timeouts

# in-memory image cache: url -> (img_bytes, mime_type)
_image_cache: dict[str, tuple[bytes, str]] = {}


def _parse_json(text: str):
    # we ask gemini for a json response. sanitise the output.

    text = re.sub(r"^```(?:json)?\s*", "", text.strip())
    text = re.sub(r"\s*```$", "", text)

    # hacky way to load first valid JSON object manifesting as array or dict
    for start, end in [("[", "]"), ("{", "}")]:
        idx = text.find(start)
        if idx == -1:
            continue
        depth = 0
        for i, c in enumerate(text[idx:], idx):
            if c == start:
                depth += 1
            elif c == end:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[idx:i+1])
                    except json.JSONDecodeError:
                        break
    raise ValueError(f"No JSON in: {text[:200]}")


async def _fetch_image_cached(url: str) -> tuple[bytes, str] | None:
    """Fetch and process an image, returning (img_bytes, mime_type). Results are cached in memory."""
    if url in _image_cache:
        log.debug("Image cache hit: %s", url)
        return _image_cache[url]

    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            r = await client.get(url, headers=HEADERS)
            r.raise_for_status()
            img_bytes = r.content

        img_type = imghdr.what(None, h=img_bytes)
        supported_types = {"jpeg", "png", "webp", "heic", "heif"}
        if img_type not in supported_types:
            return None

        if img_type == "jpg":
            img_type = "jpeg"

        if len(img_bytes) > MAX_IMAGE_BYTES or img_type != "jpeg":
            loop = asyncio.get_event_loop()
            img_bytes = await loop.run_in_executor(None, lambda: process_image(img_bytes))
            img_type = "jpeg"

        result = (img_bytes, f"image/{img_type}")
        _image_cache[url] = result
        return result

    except Exception as e:
        log.debug("Image fetch failed (%s): %s", url, e)
        return None


async def _fetch_image_b64(url: str) -> tuple[str, str] | None:
    result = await _fetch_image_cached(url)
    if result is None:
        return None
    img_bytes, mime_type = result
    return base64.b64encode(img_bytes).decode(), mime_type


def select_trendy_articles(articles, n=6):
    # Simple non-AI method: sort by length of summary + title (proxy for informativeness)
    scored = sorted(articles, key=lambda a: len(a.title) + len(a.summary), reverse=True)
    return scored[:n]


async def _append_images_to_parts(parts: list, articles, max_images: int = 3):
    """Fetch images for a list of articles and append as Gemini parts. Shared by cluster and opinion functions."""
    image_count = 0
    for a in articles:
        if image_count >= max_images:
            break
        url = getattr(a, "image_url", None) or (a.get("image_url") if isinstance(a, dict) else None)
        if not url:
            continue
        try:
            result = await asyncio.wait_for(_fetch_image_cached(url), timeout=TIMEOUT)
            if result:
                img_bytes, mime_type = result
                parts.append(genai.Part.from_data(img_bytes, mime_type=mime_type))
                image_count += 1
        except asyncio.TimeoutError:
            log.warning("Image fetch timed out: %s", url)
        except Exception:
            pass
    return image_count


async def cluster_into_trends(articles: list[Article], category: str, concern: str = "") -> list[dict]:
    """Cluster: pass ALL articles to Gemini for grouping/merging and trend extraction. Fallback to heuristic if Gemini fails."""
    source_name = "AP News" if category == "world" else "The Straits Times"
    base_prompt = CLUSTER_PROMPT.format(source_name=source_name)

    if concern:
        concern_prefix = (
            f"The user is specifically concerned about: \"{concern}\".\n"
            f"Prioritise grouping articles that are DIRECTLY relevant to this concern. "
            f"Exclude articles with no clear connection to the concern from all clusters.\n\n"
        )
        base_prompt = concern_prefix + base_prompt
    parts = [base_prompt]

    for i, a in enumerate(articles):
        parts.append(f"--- Article {i+1} ---\n")
        parts.append(f"Headline: {a.title}\n")
        if a.summary:
            parts.append(f"Summary: {a.summary[:300]}\n")

    # append up to 3 images from the first articles that have them
    articles_with_images = [a for a in articles if a.image_url]
    await _append_images_to_parts(parts, articles_with_images, max_images=3)

    resp_text = await prompt_with_timeout(parts, timeout=TIMEOUT)
    if not resp_text:
        log.warning("Skipping Gemini cluster due to timeout. Using top N articles as trends.")

        if not articles:
            return [FALLBACK_CLUSTER_MSG]

        trendy_articles = select_trendy_articles(articles, n=4)

        return [
            {
                "topic": a.title,
                "headline": a.summary if a.summary else a.title,
                "articles": [a],
            }
            for a in trendy_articles
        ]

    clusters = _parse_json(resp_text)
    trends = []
    # Gemini uses 1-based indices, we respect that
    article_map = {i + 1: a for i, a in enumerate(articles)}
    for c in clusters[:6]:
        indices = c.get("article_indices", [])
        matched = [article_map[i] for i in indices if i in article_map]
        if not matched:
            log.warning("Trend '%s' had no valid article indices: %s", c.get("topic", ""), indices)
        trends.append({
            "topic":    c.get("topic", "Untitled"),
            "headline": c.get("headline", ""),
            "articles": matched,
        })
    filtered_trends = [
        t for t in trends
        if t["articles"] and t["topic"].strip() and t["headline"].strip()
    ]
    return filtered_trends[:4]


async def extract_opinions(trend: dict) -> list[dict]:
    articles: list[Article] = trend.get("articles", [])
    if not articles or (not trend.get('topic') and not trend.get('headline')):
        return []

    parts = [OPINION_PROMPT.format(topic=trend['topic'], headline=trend['headline'])]
    for i, art in enumerate(articles):
        parts.append(f"--- Article {i+1} ({art.source}) ---\n")
        parts.append(f"Headline: {art.title}\n")
        if art.summary:
            parts.append(f"Summary: {art.summary[:300]}\n")

    # append up to 3 images from articles that have them
    articles_with_images = [a for a in articles if a.image_url]
    await _append_images_to_parts(parts, articles_with_images, max_images=3)

    resp_text = await prompt_with_timeout(parts, timeout=TIMEOUT)
    if not resp_text:
        return []
    try:
        opinions = _parse_json(resp_text)[:4]

        def fill_defaults(o):
            if not isinstance(o, dict):
                return FALLBACK_OPINION_MSG.copy()
            return {
                "label": o.get("label", "(no label)"),
                "summary": o.get("summary", "(no summary)"),
                "emotion": o.get("emotion", "neutral"),
                "stance": o.get("stance", "divided"),
            }

        valid_opinions = [fill_defaults(o) for o in opinions]

        if not valid_opinions:
            return []
        return valid_opinions
    except Exception:
        return []

async def analyze_category(articles: list[Article], category: str, concern: str = "", store: TrendStore | None = None) -> list[dict]:
    if store is None:
        store = TrendStore(Path("data"))

    trends = await cluster_into_trends(articles, category, concern=concern)
    results = []

    for trend in trends:
        trend_key = f"{trend['topic']}|{trend['headline']}"
        gemini = store.get_gemini_output(trend_key)

        if gemini:
            opinions, summary, stances, attitudes = gemini[1:5]
            if isinstance(opinions, str):
                try:
                    opinions = json.loads(opinions)
                except Exception:
                    opinions = []
            if not isinstance(opinions, list):
                opinions = []
        else:
            opinions = await extract_opinions(trend)
            summary = trend['headline']
            stances = ''
            attitudes = ''
            store.add_gemini_output(trend_key, json.dumps(opinions), summary, stances, attitudes)

        results.append({
            "topic": trend['topic'],
            "headline": trend['headline'],
            "articles": [
                {
                    "url": a.url,
                    "title": a.title,
                    "summary": a.summary,
                    "image_url": a.image_url,
                    "source": a.source,
                } for a in trend.get("articles", [])
            ],
            "opinions": opinions,
            "sources": [
                {"title": a.title, "url": a.url}
                for a in trend.get("articles", [])
            ],
        })
    return results

def process_image(img_bytes):
    img = Image.open(BytesIO(img_bytes))
    img.thumbnail((640, 640))
    buf = BytesIO()
    img.convert("RGB").save(buf, format="JPEG")
    return buf.getvalue()

async def prompt_with_timeout(parts, timeout=TIMEOUT):
    loop = asyncio.get_event_loop()
    try:
        return await asyncio.wait_for(
            loop.run_in_executor(None, lambda: prompt(parts)), timeout=timeout
        )
    except asyncio.TimeoutError:
        log.warning("Prompt call timed out after %ss", timeout)
        return None

async def analyze_for_concern(articles_world, articles_sg, user_prompt, store: TrendStore):
    """
    re-cluster articles with the user concern
    """
    world_trends, sg_trends = await asyncio.gather(
        cluster_into_trends(articles_world, "world",     concern=user_prompt),
        cluster_into_trends(articles_sg,    "singapore", concern=user_prompt),
    )

    selected_world = list(world_trends[:2])
    selected_sg = list(sg_trends[:2])

    analyzed_world, analyzed_sg = await asyncio.gather(
        asyncio.gather(*[analyze_category_trend(t, "world",     user_prompt, store) for t in selected_world]),
        asyncio.gather(*[analyze_category_trend(t, "singapore", user_prompt, store) for t in selected_sg]),
    )
    return analyzed_world, analyzed_sg

async def analyze_category_trend(trend, category, user_prompt, store):
    trend_key = f"{trend['topic']}|{trend['headline']}"
    gemini = store.get_gemini_output(trend_key)

    if gemini:
        opinions, summary, stances, attitudes = gemini[1:5]

        if isinstance(opinions, str):
            try:
                opinions = json.loads(opinions)
            except Exception:
                opinions = []

        if not isinstance(opinions, list):
            opinions = []
    else:
        opinions = await extract_opinions(trend)
        summary = trend['headline']
        stances = ""
        attitudes = ""
        store.add_gemini_output(trend_key, json.dumps(opinions), summary, stances, attitudes)

    def _f(a, field):
        return getattr(a, field, None) if hasattr(a, field) else a.get(field, "")

    raw_articles = trend.get("articles", [])
    return {
        "topic": trend['topic'],
        "headline": trend['headline'],
        "articles": [
            {
                "url":       _f(a, "url"),
                "title":     _f(a, "title"),
                "summary":   _f(a, "summary"),
                "image_url": _f(a, "image_url"),
                "source":    _f(a, "source"),
            } for a in raw_articles
        ],
        "opinions": opinions,
        "sources": [
            {"title": _f(a, "title"), "url": _f(a, "url")}
            for a in raw_articles
        ],
    }
