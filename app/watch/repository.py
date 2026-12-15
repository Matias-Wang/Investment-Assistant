"""看板資料存取：盤後快照、Podcast 單集、命中紀錄。

正式環境用 Firestore，本機開發用 JSON 檔，與既有 repositories 的切換方式一致
（`DB_BACKEND`）。
"""

from __future__ import annotations

import asyncio
import json
import os
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from app.core.config import settings
from app.core.logging import logger
from app.watch.models import Episode, MarketSnapshot, Mention


class WatchRepository(ABC):
    @abstractmethod
    async def save_snapshot(self, snap: MarketSnapshot) -> None: ...

    @abstractmethod
    async def latest_snapshots(self) -> Dict[str, MarketSnapshot]: ...

    @abstractmethod
    async def get_episode(self, episode_id: str) -> Optional[Episode]: ...

    @abstractmethod
    async def upsert_episode(self, ep: Episode) -> None: ...

    @abstractmethod
    async def list_episodes(self, limit: int = 30, status: Optional[str] = None) -> List[Episode]: ...

    @abstractmethod
    async def replace_mentions(self, episode_id: str, mentions: List[Mention]) -> None: ...

    @abstractmethod
    async def list_mentions(self, episode_ids: List[str]) -> List[Mention]: ...


class JsonWatchRepository(WatchRepository):
    """本機開發用。整份檔案讀寫，資料量小（數十集）沒有效能問題。"""

    def __init__(self, path: str):
        self.path = path
        self._lock = asyncio.Lock()

    def _load(self) -> dict:
        if not os.path.exists(self.path):
            return {"snapshots": {}, "episodes": {}, "mentions": {}}
        with open(self.path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _dump(self, data: dict) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)

    async def save_snapshot(self, snap: MarketSnapshot) -> None:
        async with self._lock:
            data = self._load()
            data["snapshots"][snap.target_key] = snap.model_dump()
            self._dump(data)

    async def latest_snapshots(self) -> Dict[str, MarketSnapshot]:
        data = self._load()
        return {k: MarketSnapshot(**v) for k, v in data["snapshots"].items()}

    async def get_episode(self, episode_id: str) -> Optional[Episode]:
        raw = self._load()["episodes"].get(episode_id)
        return Episode(**raw) if raw else None

    async def upsert_episode(self, ep: Episode) -> None:
        async with self._lock:
            data = self._load()
            data["episodes"][ep.id] = ep.model_dump()
            self._dump(data)

    async def list_episodes(self, limit: int = 30, status: Optional[str] = None) -> List[Episode]:
        eps = [Episode(**v) for v in self._load()["episodes"].values()]
        if status:
            eps = [e for e in eps if e.status == status]
        eps.sort(key=lambda e: e.published_at, reverse=True)
        return eps[:limit]

    async def replace_mentions(self, episode_id: str, mentions: List[Mention]) -> None:
        async with self._lock:
            data = self._load()
            data["mentions"][episode_id] = [m.model_dump() for m in mentions]
            self._dump(data)

    async def list_mentions(self, episode_ids: List[str]) -> List[Mention]:
        data = self._load()["mentions"]
        out: List[Mention] = []
        for eid in episode_ids:
            out.extend(Mention(**m) for m in data.get(eid, []))
        return out


class FirestoreWatchRepository(WatchRepository):
    """集合：watch_snapshots/{target_key}、watch_episodes/{id}、
    watch_episodes/{id}/mentions/{n}（命中放子集合，單集重跑時整批替換）。"""

    def __init__(self):
        from google.cloud import firestore

        kwargs = {"database": settings.FIRESTORE_DATABASE}
        if settings.GCP_PROJECT_ID:
            kwargs["project"] = settings.GCP_PROJECT_ID
        self.db = firestore.AsyncClient(**kwargs)
        self.snapshots = self.db.collection("watch_snapshots")
        self.episodes = self.db.collection("watch_episodes")

    async def save_snapshot(self, snap: MarketSnapshot) -> None:
        await self.snapshots.document(snap.target_key).set(snap.model_dump())

    async def latest_snapshots(self) -> Dict[str, MarketSnapshot]:
        out: Dict[str, MarketSnapshot] = {}
        async for doc in self.snapshots.stream():
            out[doc.id] = MarketSnapshot(**doc.to_dict())
        return out

    async def get_episode(self, episode_id: str) -> Optional[Episode]:
        doc = await self.episodes.document(episode_id).get()
        return Episode(**doc.to_dict()) if doc.exists else None

    async def upsert_episode(self, ep: Episode) -> None:
        await self.episodes.document(ep.id).set(ep.model_dump())

    async def list_episodes(self, limit: int = 30, status: Optional[str] = None) -> List[Episode]:
        from google.cloud import firestore

        q = self.episodes
        if status:
            # 只用等值條件，避免需要另建複合索引；數量少，排序在記憶體做
            q = q.where(filter=firestore.FieldFilter("status", "==", status))
            eps = [Episode(**d.to_dict()) async for d in q.stream()]
            eps.sort(key=lambda e: e.published_at, reverse=True)
            return eps[:limit]
        q = q.order_by("published_at", direction=firestore.Query.DESCENDING).limit(limit)
        return [Episode(**d.to_dict()) async for d in q.stream()]

    async def replace_mentions(self, episode_id: str, mentions: List[Mention]) -> None:
        col = self.episodes.document(episode_id).collection("mentions")
        batch = self.db.batch()
        async for doc in col.stream():
            batch.delete(doc.reference)
        for i, m in enumerate(mentions):
            batch.set(col.document(f"{i:04d}"), m.model_dump())
        await batch.commit()

    async def list_mentions(self, episode_ids: List[str]) -> List[Mention]:
        out: List[Mention] = []
        for eid in episode_ids:
            col = self.episodes.document(eid).collection("mentions")
            out.extend([Mention(**d.to_dict()) async for d in col.stream()])
        return out


_repo: Optional[WatchRepository] = None


def get_watch_repository() -> WatchRepository:
    global _repo
    if _repo is None:
        if settings.DB_BACKEND.lower() == "firestore":
            _repo = FirestoreWatchRepository()
        else:
            _repo = JsonWatchRepository(settings.WATCH_JSON_PATH)
        logger.info(f"[WatchRepository] 使用 {_repo.__class__.__name__}")
    return _repo
