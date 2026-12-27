"""股票代號的市場判斷與 yfinance 代號轉換（單一資料來源）。"""

import re

# 美股代號一律以英文字母開頭；台股與台股 ETF（0050、00878、00679B）一律以數字開頭
_US_TICKER = re.compile(r"[A-Z][A-Z.\-]*")


def is_us_ticker(ticker: str) -> bool:
    t = ticker.strip().upper()
    return bool(_US_TICKER.fullmatch(t)) and not t.endswith((".TW", ".TWO"))


def detect_asset_type(ticker: str) -> str:
    return "us_stock" if is_us_ticker(ticker) else "tw_stock"


def to_yf_symbol(ticker: str, asset_type: str = "tw_stock") -> str:
    """轉為 yfinance 代號；已帶後綴或為美股則原樣回傳。"""
    symbol = ticker.strip().upper()
    if "." in symbol or (asset_type != "tw_stock" and not symbol.isdigit()):
        return symbol
    # 債券 ETF（代號以 B 結尾，如 00679B）在櫃買中心掛牌
    if re.fullmatch(r"00\d{3}B", symbol):
        return f"{symbol}.TWO"
    return f"{symbol}.TW"
