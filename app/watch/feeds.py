"""Podcast RSS 設定與解析。

上架時間（2026-12-15 依近一年 RSS 統計，台灣時間）：
  * 股癌：每週三、六，約 9 成落在 15:00–17:00，單集約 50 分鐘。
  * 財報狗：每週一、五（偶爾週三），幾乎固定 07:02，單集 40–95 分鐘。
輪詢時段依此安排，見 `scheduler_service` 與 README。
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import List, Optional

import httpx

from app.watch.models import Episode

ITUNES_NS = "{http://www.itunes.com/dtds/podcast-1.0.dtd}"


@dataclass(frozen=True)
class PodcastFeed:
    key: str
    name: str
    rss_url: str


PODCAST_FEEDS: List[PodcastFeed] = [
    PodcastFeed(
        key="gooaye",
        name="股癌",
        rss_url="https://feeds.soundon.fm/podcasts/954689a5-3096-43a4-a80b-7810b219cef3.xml",
    ),
    PodcastFeed(
        key="statementdog",
        name="財報狗",
        rss_url="https://feed.firstory.me/rss/user/clcftm46z000201z45w1c47fi",
    ),
]


def episode_id(feed_key: str, guid: str) -> str:
    return f"{feed_key}-{hashlib.sha1(guid.encode('utf-8')).hexdigest()[:16]}"


def _parse_duration(raw: Optional[str]) -> Optional[int]:
    """itunes:duration 可能是秒數，也可能是 HH:MM:SS / MM:SS。"""
    if not raw:
        return None
    raw = raw.strip()
    try:
        if ":" in raw:
            total = 0
            for part in raw.split(":"):
                total = total * 60 + int(part)
            return total
        return int(float(raw))
    except ValueError:
        return None


def parse_feed(feed: PodcastFeed, xml_bytes: bytes, limit: int = 10) -> List[Episode]:
    """解析 RSS，回傳最新 `limit` 集（新到舊）。沒有音檔的項目略過。"""
    root = ET.fromstring(xml_bytes)
    episodes: List[Episode] = []
    for item in root.findall("./channel/item"):
        enclosure = item.find("enclosure")
        audio_url = enclosure.get("url") if enclosure is not None else None
        if not audio_url:
            continue
        guid = (item.findtext("guid") or audio_url).strip()
        try:
            published = parsedate_to_datetime(item.findtext("pubDate") or "")
            if published.tzinfo is None:
                published = published.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            published = datetime.now(timezone.utc)
        episodes.append(Episode(
            id=episode_id(feed.key, guid),
            feed_key=feed.key,
            show_name=feed.name,
            guid=guid,
            title=(item.findtext("title") or "").strip(),
            audio_url=audio_url,
            link=(item.findtext("link") or "").strip() or None,
            published_at=published.astimezone(timezone.utc).isoformat(),
            duration_seconds=_parse_duration(item.findtext(f"{ITUNES_NS}duration")),
        ))
    episodes.sort(key=lambda e: e.published_at, reverse=True)
    return episodes[:limit]


async def fetch_feed(feed: PodcastFeed, timeout: float = 30.0, limit: int = 10) -> List[Episode]:
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        resp = await client.get(feed.rss_url)
        resp.raise_for_status()
        return parse_feed(feed, resp.content, limit=limit)
