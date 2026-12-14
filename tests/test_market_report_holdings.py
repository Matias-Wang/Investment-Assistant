"""市場報告依用戶持股個人化：持股實際漲跌、個股新聞、方向矛盾攔截、卡片持股區塊。"""
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.models.domain import HoldingMove, MarketIndexItem, PortfolioItem
from app.models.llm import MarketReport, MarketReportDraft
from app.services.market_report_service import (
    MarketReportService, strip_holding_contradictions,
)
from app.utils.flex_templates import build_market_report_flex_message


def _item(ticker, name, asset_type="tw_stock"):
    return PortfolioItem(ticker=ticker, name=name, asset_type=asset_type,
                         shares=Decimal("1"), average_cost=Decimal("100"))


def _draft(insight="光聖重挫，台積電小跌。"):
    return MarketReportDraft(
        title="t", market_sentiment="保守觀望", index_summary="s",
        key_headlines=["a"], portfolio_insight=insight, actionable_takeaway="x",
    )


def _service(holdings, moves, news=None):
    repo = AsyncMock()
    repo.get_all = AsyncMock(return_value=holdings)
    news_svc = MagicMock()
    news_svc.fetch_google_news_rss = AsyncMock(return_value=news or [])
    news_svc.fetch_yfinance_news = MagicMock(return_value=[])
    svc = MarketReportService(repo, news_svc)
    svc.fetch_market_indices = MagicMock(return_value=[
        MarketIndexItem(symbol="^TWII", name="台股加權", price=1, change=0, change_percent=-1.0,
                        data_date="2026-12-11")
    ])
    svc.fetch_holding_moves = MagicMock(return_value=moves)
    svc._get_client = MagicMock()
    svc._call_gemini_report = MagicMock(return_value=_draft())
    return svc, news_svc


@pytest.mark.asyncio
async def test_prompt_contains_holding_moves_and_cause_search():
    moves = [HoldingMove(ticker="6442", name="光聖", change_percent=-9.93, data_date="2026-12-11"),
             HoldingMove(ticker="2330", name="台積電", change_percent=-1.2, data_date="2026-12-11")]
    svc, news_svc = _service([_item("6442", "光聖"), _item("2330", "台積電")], moves)

    report, _ = await svc.generate_market_report("tw")
    prompt = svc._call_gemini_report.call_args.args[1]
    assert "6442 光聖｜-9.93%" in prompt and "大幅波動" in prompt
    assert "新聞未揭露原因" in prompt
    queries = [c.args[0] for c in news_svc.fetch_google_news_rss.await_args_list]
    assert "光聖 股價 下跌 原因" in queries
    assert "台積電 股價 下跌 原因" not in queries  # 小幅波動不另搜原因
    assert report.holdings == moves


def test_fetch_holding_moves_keeps_only_report_market():
    svc = MarketReportService(AsyncMock(), MagicMock())
    import pandas as pd
    from unittest.mock import patch
    df = pd.DataFrame({"Close": [100.0, 90.0]},
                      index=pd.to_datetime(["2026-12-10", "2026-12-11"]))
    with patch("app.services.market_report_service.yf.Ticker") as T:
        T.return_value.history.return_value = df
        moves = svc.fetch_holding_moves(
            [_item("6442", "光聖"), _item("NVDA", "輝達", "us_stock")], "tw")
    assert [m.ticker for m in moves] == ["6442"]
    assert moves[0].change_percent == -10.0


def test_strip_contradictions_drops_wrong_direction_sentence():
    moves = [HoldingMove(ticker="6442", name="光聖", change_percent=-9.93)]
    text = "光聖股價強勢上漲，營運動能佳。台股整體震盪。"
    assert strip_holding_contradictions(text, moves) == "台股整體震盪。"
    ok = "光聖重挫，新聞未揭露原因。"
    assert strip_holding_contradictions(ok, moves) == ok


def test_flex_shows_holdings_section():
    report = MarketReport(**_draft().model_dump(), date_str="d",
                          holdings=[HoldingMove(ticker="6442", name="光聖", change_percent=-9.93)])
    flex = build_market_report_flex_message(report, [])
    assert "您的持股表現" in str(flex) and "-9.93%" in str(flex)
    no_holdings = build_market_report_flex_message(
        MarketReport(**_draft().model_dump(), date_str="d"), [])
    assert "您的持股表現" not in str(no_holdings)
