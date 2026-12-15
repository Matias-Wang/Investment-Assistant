"""把看板的排程掛到既有的 APScheduler（本機或 CPU 常駐時使用）。

正式環境（Cloud Run 縮到零）改由 Cloud Scheduler 呼叫：
  POST /api/trigger/watch-snapshot?market=tw   週一至五 14:30
  POST /api/trigger/watch-snapshot?market=us   週二至六 06:00
  POST /api/trigger/podcast-poll               依 PODCAST_POLL_CRONS
指令範例見 README。
"""

from __future__ import annotations

from zoneinfo import ZoneInfo

from apscheduler.triggers.cron import CronTrigger

from app.core.config import settings
from app.core.logging import logger

TAIPEI = ZoneInfo("Asia/Taipei")


def parse_poll_cron(spec: str) -> CronTrigger:
    """格式：「星期 時 分」，例如 "wed,sat 15 30"。"""
    days, hour, minute = spec.split()
    return CronTrigger(day_of_week=days, hour=int(hour), minute=int(minute), timezone=TAIPEI)


def register_watch_jobs(scheduler, snapshot_service, podcast_pipeline) -> None:
    async def tw_snapshot():
        try:
            await snapshot_service.capture_market("tw")
        except Exception as e:
            logger.error(f"[WatchScheduler] 台股快照失敗：{e}")

    async def us_snapshot():
        try:
            await snapshot_service.capture_market("us")
        except Exception as e:
            logger.error(f"[WatchScheduler] 美股快照失敗：{e}")

    async def poll():
        try:
            await podcast_pipeline.poll_and_trigger()
        except Exception as e:
            logger.error(f"[WatchScheduler] Podcast 輪詢失敗：{e}")

    scheduler.add_job(
        tw_snapshot,
        CronTrigger(day_of_week="mon-fri", hour=settings.WATCH_TW_SNAPSHOT_HOUR,
                    minute=settings.WATCH_TW_SNAPSHOT_MINUTE, timezone=TAIPEI),
        id="watch_tw_snapshot", replace_existing=True,
    )
    scheduler.add_job(
        us_snapshot,
        CronTrigger(day_of_week="tue-sat", hour=settings.WATCH_US_SNAPSHOT_HOUR,
                    minute=settings.WATCH_US_SNAPSHOT_MINUTE, timezone=TAIPEI),
        id="watch_us_snapshot", replace_existing=True,
    )
    for i, spec in enumerate(settings.PODCAST_POLL_CRONS):
        try:
            trigger = parse_poll_cron(spec)
        except Exception as e:
            logger.error(f"[WatchScheduler] 無法解析輪詢時段「{spec}」：{e}")
            continue
        scheduler.add_job(poll, trigger, id=f"watch_podcast_poll_{i}", replace_existing=True)
    logger.info(f"[WatchScheduler] 已登記盤後快照 2 個、Podcast 輪詢 {len(settings.PODCAST_POLL_CRONS)} 個時段")
