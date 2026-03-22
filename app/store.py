import json
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

log = logging.getLogger(__name__)

class TrendStore:
    def __init__(self, data_dir: Path):
        self.dir = data_dir

    def _path(self, date: str) -> Path:
        return self.dir / f"{date}.json"

    def has_today(self) -> bool:
        date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return self._path(date).exists()

    def save(self, date: str, payload: dict):
        self._path(date).write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        self._evict_old()
        log.info("Saved trends for %s", date)

    def get(self, date: str) -> dict | None:
        p = self._path(date)
        if not p.exists():
            return None
        return json.loads(p.read_text())

    def available_dates(self) -> list[str]:
        dates = sorted(
            p.stem for p in self.dir.glob("????-??-??.json")
        )
        return dates[-3:]  # most recent 3

    def _evict_old(self):
        cutoff = datetime.now(timezone.utc) - timedelta(days=3)
        for p in self.dir.glob("????-??-??.json"):
            try:
                d = datetime.strptime(p.stem, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                if d < cutoff:
                    p.unlink()
                    log.info("Evicted old trend file: %s", p.name)
            except ValueError:
                pass

    def _db_path(self):
        return self.dir / "articles.db"

    def _get_conn(self):
        return sqlite3.connect(self._db_path())

    def _create_tables(self):
        with self._get_conn() as conn:
            cur = conn.cursor()
            cur.execute('''
                CREATE TABLE IF NOT EXISTS articles (
                    url TEXT PRIMARY KEY,
                    title TEXT,
                    content TEXT,
                    site TEXT,
                    date TEXT
                )
            ''')
            cur.execute('''
                CREATE TABLE IF NOT EXISTS gemini_outputs (
                    url TEXT PRIMARY KEY,
                    opinions TEXT,
                    summary TEXT,
                    stances TEXT,
                    attitudes TEXT,
                    FOREIGN KEY(url) REFERENCES articles(url)
                )
            ''')
            conn.commit()

    def get_article(self, url: str):
        self._create_tables()
        with self._get_conn() as conn:
            cur = conn.cursor()
            cur.execute('SELECT * FROM articles WHERE url=?', (url,))
            return cur.fetchone()

    def add_article(self, url: str, title: str, content: str, site: str, date: str):
        self._create_tables()
        with self._get_conn() as conn:
            cur = conn.cursor()
            cur.execute('''
                INSERT OR IGNORE INTO articles (url, title, content, site, date)
                VALUES (?, ?, ?, ?, ?)
            ''', (url, title, content, site, date))
            conn.commit()

    def get_gemini_output(self, url: str):
        self._create_tables()
        with self._get_conn() as conn:
            cur = conn.cursor()
            cur.execute('SELECT * FROM gemini_outputs WHERE url=?', (url,))
            return cur.fetchone()

    def add_gemini_output(self, url: str, opinions: str, summary: str, stances: str, attitudes: str):
        self._create_tables()
        with self._get_conn() as conn:
            cur = conn.cursor()
            cur.execute('''
                INSERT OR REPLACE INTO gemini_outputs (url, opinions, summary, stances, attitudes)
                VALUES (?, ?, ?, ?, ?)
            ''', (url, opinions, summary, stances, attitudes))
            conn.commit()
