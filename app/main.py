import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
import asyncio

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, Form
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel

from app.analyzer import analyze_for_concern
from app.fetcher import fetch_all_news, refresh_news_cache, _news_cache
from app.gemini_util import prompt, transcribe_audio, gemma_chat
from app.pipeline import refresh_all_trends
from app.localization import FALLBACK_CLUSTER_MSG
from app.store import TrendStore


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

store = TrendStore(DATA_DIR)
scheduler = AsyncIOScheduler(timezone="UTC")

user_concern = None
_concern_cache = {"concern": None, "result": None, "status": "idle"}

@asynccontextmanager
async def lifespan(app: FastAPI):
    global user_concern
    if not store.has_today():
        log.info("Running initial fetch...")
        await refresh_all_trends(store, user_concern or "")
    scheduler.add_job(refresh_all_trends, "interval", minutes=5, args=[store, user_concern or ""],
                      id="refresh", replace_existing=True)
    scheduler.start()
    yield
    scheduler.shutdown()


app = FastAPI(title="MoodX", lifespan=lifespan)

@app.get("/", response_class=HTMLResponse)
async def splash():
    global user_concern
    user_concern = None # necessary to reset concern

    return Path("templates/splash.html").read_text()


@app.get("/trend", response_class=HTMLResponse)
async def trend():
    global user_concern
    if not user_concern or not str(user_concern).strip():
        return RedirectResponse(url="/")

    return Path("templates/trend.html").read_text()


@app.get("/api/trends")
async def get_trends(date: str | None = None):
    global user_concern
    if not user_concern or not str(user_concern).strip():
        if date is None:
            date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        data = store.get(date)

        if data is None:
            return JSONResponse({"status": "unavailable", "trends": [FALLBACK_CLUSTER_MSG]})

        return JSONResponse(data)

    # serve from cache once ready
    if _concern_cache["concern"] == user_concern and _concern_cache["status"] in ("done", "backfilling"):
        return JSONResponse(_concern_cache["result"])

    # otherwise, keep the frontend polling
    return JSONResponse({
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "refreshed_at": datetime.now(timezone.utc).isoformat(),
        "world": [], "singapore": [],
        "status": "refreshing",
    })


@app.get("/api/dates")
async def get_dates():
    return JSONResponse(store.available_dates())

@app.post("/api/refresh")
async def trigger_refresh():
    asyncio.create_task(safe_refresh(store))
    return {"status": "refreshing"}


@app.post("/api/submit_concern")
async def submit_concern(concern: str = Form(""), audio: UploadFile = None):
    global user_concern, _concern_cache # the cache is important for the pretty loading displays
    user_concern = None
    # takes statuses idle -> loading -> done (and hopefully not error)
    _concern_cache = {"concern": None, "result": None, "status": "idle"}
    
    if audio:
        audio_bytes = await audio.read()
        user_concern = transcribe_audio(audio_bytes)
    elif concern:
        user_concern = concern.strip()
    else:
        return JSONResponse({"error": "No concern provided."}, status_code=400)

    asyncio.create_task(_run_concern_analysis(user_concern))
    return {"status": "ok"}


async def _run_concern_analysis(concern: str):
    global _concern_cache
    _concern_cache = {"concern": concern, "result": None, "status": "loading"}

    log.info("Starting concern analysis for: %s", concern)
    try:
        news = _news_cache if _news_cache["world"] and _news_cache["singapore"] else await fetch_all_news()
        analyzed_world, analyzed_sg = await analyze_for_concern(
            news["world"], news["singapore"], concern, store
        )

        def _all_opinions_ready(world, sg):
            for trend in list(world) + list(sg):
                if not trend.get("opinions"):
                    return False
            return True

        # duplicate the status assignment in cache['result']
        _concern_cache = {
            "concern": concern,
            "status": "done",
            "result": {
                "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                "refreshed_at": datetime.now(timezone.utc).isoformat(),
                "world": list(analyzed_world),
                "singapore": list(analyzed_sg),
                "status": "done" if _all_opinions_ready(analyzed_world, analyzed_sg) else "backfilling",
            },
        }
        log.info("Concern analysis complete for: %s", concern)

    except Exception as e:
        log.error("Concern analysis failed: %s", e)
        _concern_cache["status"] = "error"
        _concern_cache["result"] = {
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "refreshed_at": datetime.now(timezone.utc).isoformat(),
            "world": [], "singapore": [],
            "status": "error",
        }

refresh_lock = asyncio.Lock()
refresh_running = False

async def safe_refresh(store):
    global refresh_running
    async with refresh_lock:
        if refresh_running:
            return
        refresh_running = True
        try:
            await refresh_news_cache()
            await refresh_all_trends(store, user_concern or "")
        finally:
            refresh_running = False

### Chat feature ###
class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []

@app.post("/api/chat")
async def chat(req: ChatRequest):
    concern_str = user_concern or "general news"
    trend_summary = ""
    if _concern_cache.get("status") == "done" and _concern_cache.get("result"):
        result = _concern_cache["result"]
        topics = [t["topic"] for section in ("world", "singapore")
                  for t in result.get(section, []) if t.get("topic")]
        if topics:
            trend_summary = "Current trending topics: " + ", ".join(topics) + "."

    system_turn = {
        "role": "user",
        "content": (
            f"You are What in the World, a concise news analysis assistant. "
            f"The user is interested in: '{concern_str}'. {trend_summary} "
            f"Answer questions about these trends and public attitudes. "
            f"Be brief. 2 to 4 sentences maximum per reply."
        )
    }
    # Gemma has no system role — prepend as first user turn with a model ack
    grounding = [
        system_turn,
        {"role": "model", "content": "Understood. I'm ready to discuss these trends."},
    ]
    messages = grounding + req.history + [{"role": "user", "content": req.message}]
    try:
        reply = await asyncio.get_event_loop().run_in_executor(
            None, lambda: gemma_chat(messages)
        )
        return JSONResponse({"reply": reply.strip()})
    except Exception as e:
        log.error("Gemma chat error: %s", e)
        return JSONResponse({"reply": "Sorry, I couldn't process that right now."}, status_code=500)
