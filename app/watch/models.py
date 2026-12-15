"""看板資料模型。"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class NewsHeadline(BaseModel):
    title: str
    link: Optional[str] = None
    publisher: Optional[str] = None
    published_at: Optional[str] = None


class MarketSnapshot(BaseModel):
    """盤後快照：一檔標的在某個交易日收盤後的數據。"""
    target_key: str
    name: str
    market: str
    trade_date: str                      # YYYY-MM-DD（該市場當地日期）
    close: Optional[float] = None
    change_pct: Optional[float] = None
    volume: Optional[float] = None
    sma20: Optional[float] = None
    news: List[NewsHeadline] = Field(default_factory=list)
    captured_at: str                     # ISO 時間（UTC）


class TranscriptSegment(BaseModel):
    start: float                         # 秒
    end: float
    text: str
    avg_logprob: Optional[float] = None  # Whisper 該段平均 log 機率，越接近 0 越有把握
    no_speech_prob: Optional[float] = None


class Mention(BaseModel):
    """Podcast 中對某標的的一次命中。"""
    episode_id: str
    target_key: str
    target_name: str
    relation: str                        # direct / indirect
    confidence: str                      # reliable / inferred
    matched_term: str                    # 實際對到的字詞
    start: float                         # 時間碼（秒）
    quote: str                           # 原句（含前後文）
    reason: str = ""                     # 為何判成此可信度，給人看的說明


class EpisodeSummary(BaseModel):
    target_key: str
    summary: str
    stance: str = "中性"                 # 看多 / 看空 / 中性


class Episode(BaseModel):
    id: str                              # feed_key + RSS guid 的雜湊
    feed_key: str
    show_name: str
    guid: str
    title: str
    audio_url: str
    link: Optional[str] = None
    published_at: str                    # ISO 時間（UTC）
    duration_seconds: Optional[int] = None
    status: str = "pending"              # pending / processing / done / failed
    error: Optional[str] = None
    started_at: Optional[str] = None
    attempts: int = 0
    processed_at: Optional[str] = None
    mention_count: int = 0
    summaries: List[EpisodeSummary] = Field(default_factory=list)
