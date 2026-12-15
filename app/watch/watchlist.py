"""看板追蹤標的與命中規則（單一資料來源）。

命中分兩種「關聯」與兩種「可信度」，彼此獨立：

關聯 (relation)
  * direct   直接命中：講到代號、公司名稱、簡稱或俗稱。
  * indirect 間接相關：沒點名公司，但講到它的供應鏈、客戶或題材。

可信度 (confidence)
  * reliable 轉寫可靠：轉錄文字逐字對到 `aliases`，且該段 Whisper 信心分數達門檻。
  * inferred AI 依上下文推測：只對到 `homophones`（同音或近音誤寫），
             或該段信心分數偏低。

ETF 規則：只有直接點名 ETF 本身才算命中，不往成分股展開。
因此 QQQ 的 `indirect` 只放「那斯達克 100」這類指數名稱，不放輝達、蘋果。

新增或調整標的，直接改 `WATCH_TARGETS` 即可，比對器與看板都從這裡讀。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass(frozen=True)
class WatchTarget:
    key: str                 # 內部識別碼，也是 Firestore 文件 id
    name: str                # 看板顯示名稱
    market: str              # "tw" 或 "us"
    yf_symbol: str           # yfinance 代號
    kind: str = "stock"      # stock / etf / index
    news_query: str = ""     # 新聞檢索關鍵字
    aliases: List[str] = field(default_factory=list)
    homophones: List[str] = field(default_factory=list)
    indirect: List[str] = field(default_factory=list)


WATCH_TARGETS: List[WatchTarget] = [
    WatchTarget(
        key="6442",
        name="光聖",
        market="tw",
        yf_symbol="6442.TW",
        news_query="光聖 6442",
        aliases=["光聖", "6442"],
        # Whisper 對「光聖」常見的同音誤寫
        homophones=["光生", "光昇", "光升", "光勝", "光盛", "廣聖"],
        indirect=["CPO", "共同封裝光學", "矽光子", "光通訊", "光收發", "光模組", "光纖", "800G", "1.6T"],
    ),
    WatchTarget(
        key="2330",
        name="台積電",
        market="tw",
        yf_symbol="2330.TW",
        news_query="台積電 2330",
        aliases=["台積電", "台積", "臺積電", "2330", "TSMC", "TSM", "GG", "護國神山"],
        homophones=["台機電", "台雞電", "台基電", "太積電", "抬積電"],
        indirect=["CoWoS", "先進封裝", "晶圓代工", "2奈米", "3奈米", "2nm", "3nm", "輝達", "NVIDIA", "博通", "Broadcom"],
    ),
    WatchTarget(
        key="IXIC",
        name="納斯達克指數",
        market="us",
        yf_symbol="^IXIC",
        kind="index",
        news_query="那斯達克指數",
        aliases=["納斯達克指數", "那斯達克指數", "納斯達克", "那斯達克", "納指", "那指", "Nasdaq"],
        homophones=["拿斯達克", "那斯達", "納斯達"],
        indirect=["美股科技股", "科技七巨頭", "七巨頭"],
    ),
    WatchTarget(
        key="QQQ",
        name="QQQ",
        market="us",
        yf_symbol="QQQ",
        kind="etf",
        news_query="QQQ ETF",
        aliases=["QQQ", "三Q", "3Q"],
        homophones=["QQ Q", "Q Q Q"],
        # ETF 規則：只放指數名稱，不放成分股
        indirect=["那斯達克100", "納斯達克100", "Nasdaq 100", "Nasdaq100", "QQQM"],
    ),
    WatchTarget(
        key="SPCX",
        name="SpaceX",
        market="us",
        yf_symbol="SPCX",
        news_query="SpaceX SPCX",
        aliases=["SpaceX", "Space X", "SPCX", "太空探索"],
        homophones=["Space 叉", "Space Ex", "SpaceEx"],
        indirect=["星鏈", "Starlink", "星艦", "Starship", "低軌衛星"],
    ),
]


def get_target(key: str) -> Optional[WatchTarget]:
    for t in WATCH_TARGETS:
        if t.key == key:
            return t
    return None


# 給 Whisper 的提示詞：把標的名稱放進去，能明顯降低同音字誤寫，
# 並引導輸出繁體中文（Whisper 預設常輸出簡體）。
WHISPER_INITIAL_PROMPT = (
    "以下是繁體中文的台灣財經 Podcast，內容會提到台積電、光聖、"
    "那斯達克指數、QQQ、SpaceX、輝達、CPO、CoWoS 等。"
)
