"""美股與 ETF 記帳：市場／幣別判斷、yfinance 代號與口語解析。"""

import pytest

from app.core.ticker import detect_asset_type, to_yf_symbol
from app.models.domain import PortfolioItem
from app.models.slm import NLUIntent
from app.repositories.json_repo import JsonPortfolioRepository
from app.services.nlu_rules import RuleBasedNLU


@pytest.mark.parametrize("ticker,asset_type,symbol", [
    ("QQQ", "us_stock", "QQQ"),
    ("BRK.B", "us_stock", "BRK.B"),
    ("0050", "tw_stock", "0050.TW"),
    ("00878", "tw_stock", "00878.TW"),
    ("00981A", "tw_stock", "00981A.TW"),
    ("00679B", "tw_stock", "00679B.TWO"),
    ("2330.TW", "tw_stock", "2330.TW"),
])
def test_market_and_symbol(ticker, asset_type, symbol):
    assert detect_asset_type(ticker) == asset_type
    assert to_yf_symbol(ticker, asset_type) == symbol


@pytest.mark.asyncio
async def test_line_style_buy_records_us_etf_in_usd(tmp_path):
    """LINE 記帳只給代號、股數、價格，QQQ 仍須存成美股／美元。"""
    repo = JsonPortfolioRepository(str(tmp_path / "assets.json"))
    await repo.record_buy(ticker="QQQ", shares=10, price=600)
    await repo.record_buy(ticker="00878", shares=1000, price=22)

    us, tw = await repo.get_by_ticker("QQQ"), await repo.get_by_ticker("00878")
    assert (us.asset_type, us.currency) == ("us_stock", "USD")
    assert (tw.asset_type, tw.currency) == ("tw_stock", "TWD")


def test_existing_misrecorded_us_holding_is_fixed_on_load():
    item = PortfolioItem(ticker="QQQ", name="QQQ", asset_type="tw_stock",
                         currency="TWD", shares=10, average_cost=600)
    assert (item.asset_type, item.currency) == ("us_stock", "USD")


@pytest.mark.parametrize("text,ticker,shares,price", [
    ("買了 00878 1000股 22.5元", "00878", 1000, 22.5),
    ("買 00878 22.5 1張", "00878", 1000, 22.5),
    ("買了 00679B 2張 27元", "00679B", 2000, 27),
    ("買 元大台灣50 90 10股", "0050", 10, 90),
    ("買了富邦納斯達克Ｑ 100股 95元", "00662", 100, 95),
    ("買 富邦NASDAQ 100股 95元", "00662", 100, 95),
    ("買 QQQ 2股 680元", "QQQ", 2, 680),
    ("買 台積電 2330 1050 8股", "2330", 8, 1050),
])
def test_spoken_etf_buy(text, ticker, shares, price):
    r = RuleBasedNLU().parse(text)
    assert r.intent == NLUIntent.RECORD_BUY
    assert (r.ticker, r.shares, r.price) == (ticker, shares, price)
