"""Cloud Run Job 進入點：處理所有待轉錄的 Podcast 單集。

    python -m app.watch.job

由 `PodcastPipeline.trigger_processing()` 在發現新單集時啟動；
也可在 GCP 主控台手動執行來補跑。
"""

from __future__ import annotations

import asyncio

from app.core.logging import logger
from app.watch.podcast_pipeline import PodcastPipeline
from app.watch.repository import get_watch_repository


async def main() -> None:
    line_service = None
    try:
        from app.repositories.factory import (
            get_config_repository,
            get_portfolio_repository,
            get_session_repository,
        )
        from app.services.line_bot_service import LineBotService
        from app.services.slm_service import SLMService

        line_service = LineBotService(
            config_repo=get_config_repository(),
            portfolio_repo=get_portfolio_repository(),
            session_repo=get_session_repository(),
            slm_service=SLMService(),
        )
    except Exception as e:  # 推播失敗不該擋住轉錄
        logger.warning(f"[PodcastJob] LINE 服務初始化失敗，本次不推播：{e}")

    pipeline = PodcastPipeline(repo=get_watch_repository(), line_service=line_service)
    done = await pipeline.process_pending()
    logger.info(f"[PodcastJob] 本次處理 {len(done)} 集：" + "、".join(f"{e.title}({e.status})" for e in done))


if __name__ == "__main__":
    asyncio.run(main())
