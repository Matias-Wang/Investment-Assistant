"""第二段：事件驅動排程——偵測到新單集才下載、轉錄、比對持股。

流程
  1. `poll()`：讀 RSS，把沒看過的單集記成 pending。（便宜，排程頻繁呼叫）
  2. 有新單集時觸發處理：
     * 正式環境：啟動 Cloud Run Job（轉錄一集要十幾分鐘，超過服務請求的時限）。
     * 本機：直接在背景執行緒跑。
  3. `process_pending()`：逐集下載 → Whisper 轉錄 → 比對 → Gemini 整理 → 寫入 → LINE 推播。

此模組只整理資訊，不呼叫任何券商介面，也沒有任何下單功能。
"""

from __future__ import annotations

import asyncio
import os
from datetime import datetime, timedelta, timezone
from typing import Callable, List, Optional

from app.core.config import settings
from app.core.logging import logger
from app.watch.feeds import PODCAST_FEEDS, PodcastFeed, fetch_feed
from app.watch.matcher import match_segments
from app.watch.models import Episode, Mention
from app.watch.repository import WatchRepository
from app.watch.summarizer import MentionSummarizer

# 處理中超過此時間視為卡住（Job 被中斷），下次重新處理
STUCK_AFTER = timedelta(hours=2)
# 失敗重試上限，避免壞掉的音檔每次輪詢都重跑
MAX_ATTEMPTS = 3


def _now() -> datetime:
    return datetime.now(timezone.utc)


def format_timecode(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def build_line_message(ep: Episode, mentions: List[Mention], dashboard_url: str = "") -> str:
    lines = [f"🎙 {ep.show_name}｜{ep.title}"]
    by_target: dict[str, List[Mention]] = {}
    for m in mentions:
        by_target.setdefault(m.target_key, []).append(m)
    for key, ms in by_target.items():
        direct = [m for m in ms if m.relation == "direct"]
        first = min(ms, key=lambda m: m.start)
        tag = "直接提到" if direct else "間接相關"
        reliable = sum(1 for m in ms if m.confidence == "reliable")
        conf = f"可靠 {reliable}／推測 {len(ms) - reliable}"
        lines.append(f"・{ms[0].target_name}：{tag}（{conf}），首次 {format_timecode(first.start)}")
    summary_map = {s.target_key: s for s in ep.summaries}
    for key in by_target:
        s = summary_map.get(key)
        if s:
            lines.append(f"  └ {s.stance}：{s.summary}")
    if dashboard_url:
        lines.append(f"看板：{dashboard_url}")
    lines.append("※ 僅供追蹤參考，非投資建議")
    return "\n".join(lines)[:4900]  # LINE 單則文字上限 5000


class PodcastPipeline:
    def __init__(
        self,
        repo: WatchRepository,
        transcriber_factory: Optional[Callable[[], object]] = None,
        summarizer: Optional[MentionSummarizer] = None,
        line_service=None,
        feeds: Optional[List[PodcastFeed]] = None,
    ):
        self.repo = repo
        self._transcriber_factory = transcriber_factory
        self._transcriber = None
        self.summarizer = summarizer or MentionSummarizer()
        self.line_service = line_service
        self.feeds = feeds if feeds is not None else PODCAST_FEEDS

    # ---------- 第 1 步：輪詢 ----------

    async def poll(self) -> List[Episode]:
        """回傳本次新發現的 pending 單集。
        首次執行時，只把近 `PODCAST_BACKFILL_DAYS` 天的單集排入處理，更早的記成 skipped，
        避免一上線就轉錄幾百集舊節目。"""
        cutoff = _now() - timedelta(days=settings.PODCAST_BACKFILL_DAYS)
        new_eps: List[Episode] = []
        for feed in self.feeds:
            try:
                eps = await fetch_feed(feed, limit=5)
            except Exception as e:
                logger.error(f"[Podcast] 讀取 {feed.name} RSS 失敗：{e}")
                continue
            for ep in eps:
                if await self.repo.get_episode(ep.id):
                    continue
                if datetime.fromisoformat(ep.published_at) < cutoff:
                    ep.status = "skipped"
                    await self.repo.upsert_episode(ep)
                    continue
                await self.repo.upsert_episode(ep)
                new_eps.append(ep)
                logger.info(f"[Podcast] 新單集：{feed.name}｜{ep.title}")
        return new_eps

    async def poll_and_trigger(self) -> dict:
        new_eps = await self.poll()
        retry = await self._episodes_needing_work()
        triggered = None
        if new_eps or retry:
            triggered = await self.trigger_processing()
        return {
            "new": [e.title for e in new_eps],
            "pending": len(retry),
            "triggered": triggered,
        }

    async def _episodes_needing_work(self) -> List[Episode]:
        pending = await self.repo.list_episodes(limit=20, status="pending")
        processing = await self.repo.list_episodes(limit=20, status="processing")
        stuck = [
            e for e in processing
            if e.started_at and _now() - datetime.fromisoformat(e.started_at) > STUCK_AFTER
        ]
        return pending + stuck

    async def trigger_processing(self) -> str:
        if settings.PODCAST_JOB_NAME and settings.GCP_PROJECT_ID:
            await asyncio.to_thread(self._run_cloud_run_job)
            return "cloud_run_job"
        # 本機：背景執行，不阻塞輪詢的回應
        asyncio.get_running_loop().create_task(self.process_pending())
        return "local"

    def _run_cloud_run_job(self) -> None:
        import google.auth
        from google.auth.transport.requests import AuthorizedSession

        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        url = (
            f"https://run.googleapis.com/v2/projects/{settings.GCP_PROJECT_ID}"
            f"/locations/{settings.PODCAST_JOB_REGION}/jobs/{settings.PODCAST_JOB_NAME}:run"
        )
        resp = AuthorizedSession(creds).post(url, json={}, timeout=30)
        if resp.status_code >= 300:
            raise RuntimeError(f"啟動 Cloud Run Job 失敗：HTTP {resp.status_code} {resp.text[:200]}")
        logger.info(f"[Podcast] 已啟動 Cloud Run Job {settings.PODCAST_JOB_NAME}")

    # ---------- 第 2 步：處理 ----------

    def _get_transcriber(self):
        if self._transcriber is None:
            if self._transcriber_factory:
                self._transcriber = self._transcriber_factory()
            else:
                from app.watch.transcriber import WhisperTranscriber

                self._transcriber = WhisperTranscriber()
        return self._transcriber

    async def process_pending(self, max_episodes: int = 4) -> List[Episode]:
        todo = (await self._episodes_needing_work())[:max_episodes]
        # 舊的先做，推播順序才會和上架順序一致
        todo.sort(key=lambda e: e.published_at)
        done: List[Episode] = []
        for ep in todo:
            done.append(await self.process_episode(ep))
        return done

    async def process_episode(self, ep: Episode) -> Episode:
        if ep.attempts >= MAX_ATTEMPTS:
            ep.status = "failed"
            await self.repo.upsert_episode(ep)
            return ep

        ep.status = "processing"
        ep.attempts += 1
        ep.started_at = _now().isoformat()
        await self.repo.upsert_episode(ep)
        audio_path = None
        try:
            from app.watch.transcriber import download_audio

            audio_path = await asyncio.to_thread(download_audio, ep.audio_url)
            segments = await asyncio.to_thread(self._get_transcriber().transcribe, audio_path)
            mentions = match_segments(ep.id, segments)
            mentions, summaries = await asyncio.to_thread(
                self.summarizer.review, ep.show_name, ep.title, mentions
            )
            await self.repo.replace_mentions(ep.id, mentions)
            ep.summaries = summaries
            ep.mention_count = len(mentions)
            ep.status = "done"
            ep.error = None
            ep.processed_at = _now().isoformat()
            await self.repo.upsert_episode(ep)
            logger.info(f"[Podcast] 完成 {ep.show_name}｜{ep.title}：{len(mentions)} 筆命中")
            if mentions:
                await self._notify(ep, mentions)
        except Exception as e:
            logger.error(f"[Podcast] 處理失敗 {ep.title}：{e}")
            ep.status = "failed" if ep.attempts >= MAX_ATTEMPTS else "pending"
            ep.error = f"{type(e).__name__}: {e}"[:500]
            await self.repo.upsert_episode(ep)
        finally:
            if audio_path and os.path.exists(audio_path):
                os.remove(audio_path)
        return ep

    async def _notify(self, ep: Episode, mentions: List[Mention]) -> None:
        if not self.line_service:
            return
        from app.controllers.watch_controller import build_dashboard_link

        url = build_dashboard_link(settings.SERVICE_BASE_URL, f"ep-{ep.id}")
        try:
            await self.line_service.push_text(build_line_message(ep, mentions, url))
        except Exception as e:
            logger.warning(f"[Podcast] LINE 推播失敗：{e}")
