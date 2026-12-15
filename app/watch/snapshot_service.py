"""第一段：固定盤後排程——抓追蹤標的的收盤數據與新聞，寫入看板。"""

from __future__ import annotations

import asyncio
import math
from datetime import datetime, timezone
from typing import List, Optional

import yfinance as yf

from app.core.logging import logger
from app.core.retry import with_retry
from app.services.news_service import NewsService
from app.watch.models import MarketSnapshot, NewsHeadline
from app.watch.repository import WatchRepository
from app.watch.watchlist import WATCH_TARGETS, WatchTarget

MAX_HEADLINES = 5


def _finite(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


class SnapshotService:
    def __init__(self, repo: WatchRepository, news_service: NewsService):
        self.repo = repo
        self.news_service = news_service

    @with_retry(max_attempts=3, initial_delay=1.0, backoff_factor=2.0)
    def _history(self, symbol: str):
        return yf.Ticker(symbol).history(period="3mo", timeout=10)

    def build_quote(self, target: WatchTarget) -> dict:
        df = self._history(target.yf_symbol)
        if df is None or df.empty or "Close" not in df.columns:
            raise ValueError(f"查無 {target.yf_symbol} 行情")
        closes = df["Close"].dropna()
        last = _finite(closes.iloc[-1])
        prev = _finite(closes.iloc[-2]) if len(closes) >= 2 else None
        change_pct = round((last - prev) / prev * 100, 2) if last and prev else None
        sma20 = round(float(closes.tail(20).mean()), 2) if len(closes) >= 20 else None
        volume = _finite(df["Volume"].iloc[-1]) if "Volume" in df.columns else None
        return {
            "trade_date": closes.index[-1].strftime("%Y-%m-%d"),
            "close": round(last, 2) if last else None,
            "change_pct": change_pct,
            "volume": volume,
            "sma20": sma20,
        }

    async def fetch_headlines(self, target: WatchTarget) -> List[NewsHeadline]:
        # yfinance 在本機與 Cloud Run 都能用；Google News RSS 在 Cloud Run 會被擋，只當備援
        asset_type = "tw_stock" if target.market == "tw" else "us_stock"
        items = await asyncio.to_thread(self.news_service.fetch_yfinance_news, target.yf_symbol, asset_type)
        if not items:
            try:
                items = await self.news_service.fetch_google_news_rss(target.news_query)
            except Exception as e:
                logger.info(f"[Snapshot] Google News 備援失敗 {target.key}: {e}")
                items = []
        return [
            NewsHeadline(title=n.title, link=n.link, publisher=n.publisher, published_at=n.published_at)
            for n in items[:MAX_HEADLINES]
        ]

    async def capture_target(self, target: WatchTarget) -> Optional[MarketSnapshot]:
        try:
            quote = await asyncio.to_thread(self.build_quote, target)
        except Exception as e:
            logger.error(f"[Snapshot] {target.key} 行情失敗：{e}")
            return None
        news = await self.fetch_headlines(target)
        snap = MarketSnapshot(
            target_key=target.key,
            name=target.name,
            market=target.market,
            news=news,
            captured_at=datetime.now(timezone.utc).isoformat(),
            **quote,
        )
        await self.repo.save_snapshot(snap)
        return snap

    async def capture_market(self, market: str) -> List[MarketSnapshot]:
        """market: tw / us / all"""
        targets = [t for t in WATCH_TARGETS if market == "all" or t.market == market]
        results = await asyncio.gather(*(self.capture_target(t) for t in targets))
        snaps = [s for s in results if s]
        logger.info(f"[Snapshot] {market} 完成 {len(snaps)}/{len(targets)} 檔")
        return snaps
