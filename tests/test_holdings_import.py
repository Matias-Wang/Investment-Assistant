"""庫存截圖更新持股：查核、差異比對、確認後寫入。Gemini 與網路一律以替身取代。"""

import asyncio
import time
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.repositories.json_repo import JsonConfigRepository, JsonPortfolioRepository, MemorySessionRepository
from app.services.holdings_import import (
    HoldingRow, HoldingsImporter, HoldingsScreenshot, NotHoldingsImage, format_plan,
)
from app.services.line_bot_service import LineBotService

OFFICIAL = {
    "0050": "元大台灣50", "00631L": "元大台灣50正2", "00662": "富邦NASDAQ",
    "00878": "國泰永續高股息", "00919": "群益台灣精選高息", "2330": "台積電",
}


def shot(*rows):
    return HoldingsScreenshot(is_holdings=True, rows=[HoldingRow(**r) for r in rows])


def one(*rows):
    return [shot(*rows)]


@pytest.fixture
def importer(tmp_path):
    imp = HoldingsImporter(JsonPortfolioRepository(str(tmp_path / "assets.json")))
    imp._official_names = AsyncMock(return_value=OFFICIAL)
    return imp


@pytest.mark.asyncio
async def test_new_and_updated_holdings(importer):
    await importer.portfolio_repo.record_buy("00878", 1000, 22)
    await importer.portfolio_repo.record_buy("2330", 8, 1050)
    plan = await importer.build_plan(one(
        dict(ticker="00878", name="國泰永續高股息", shares=1230, unit="股", average_cost=22.5),
        dict(ticker="QQQ", name="Invesco QQQ", shares=2, unit="股", average_cost=600, currency="USD"),
    ))
    assert [(c.ticker, c.shares, c.old_shares) for c in plan.changes] == [("00878", 1230, 1000), ("QQQ", 2, None)]
    assert plan.not_in_image == ["2330 2330"]
    # 預覽階段不寫入
    assert (await importer.portfolio_repo.get_by_ticker("00878")).shares == 1000

    await importer.apply(plan.changes)
    tw, us = [await importer.portfolio_repo.get_by_ticker(t) for t in ("00878", "QQQ")]
    assert (tw.shares, tw.average_cost, tw.name) == (1230, Decimal("22.5"), "國泰永續高股息")
    assert (us.asset_type, us.currency) == ("us_stock", "USD")
    # 截圖沒有的持股維持原狀
    assert (await importer.portfolio_repo.get_by_ticker("2330")).shares == 8


@pytest.mark.asyncio
@pytest.mark.parametrize("name,ticker", [
    ("富邦NASDAQ", "00662"), ("元大台灣50", "0050"), ("群益台灣精選", "00919"),
])
async def test_name_only_rows_resolve_ticker(importer, name, ticker):
    plan = await importer.build_plan(one(dict(name=name, shares=10, unit="股", average_cost=50)))
    assert [c.ticker for c in plan.changes] == [ticker]


@pytest.mark.asyncio
async def test_ambiguous_name_is_skipped(importer):
    plan = await importer.build_plan(one(dict(name="元大", shares=10, unit="股", average_cost=50)))
    assert plan.changes == [] and "認不出代號" in plan.skipped[0]


@pytest.mark.asyncio
async def test_lots_and_odd_lots_are_merged(importer):
    plan = await importer.build_plan(one(
        dict(ticker="0050", shares=1, unit="張", average_cost=80),
        dict(ticker="0050", shares=1000, unit="股", total_cost=90000),
    ))
    assert (plan.changes[0].shares, plan.changes[0].average_cost) == (2000, 85)


@pytest.mark.asyncio
async def test_partially_unreadable_ticker_is_not_updated(importer):
    plan = await importer.build_plan(one(
        dict(ticker="0050", shares=1, unit="張", average_cost=80),
        dict(ticker="0050", shares=None, unit="股", average_cost=90),
    ))
    assert plan.changes == [] and any("整檔不更新" in s for s in plan.skipped)


@pytest.mark.asyncio
async def test_us_holding_with_twd_cost(importer):
    row = dict(ticker="QQQ", shares=3, unit="股", average_cost=19000, currency="TWD")
    assert (await importer.build_plan(one(row))).changes == []
    await importer.portfolio_repo.record_buy("QQQ", 2, 600)
    change = (await importer.build_plan(one(row))).changes[0]
    assert (change.shares, change.average_cost) == (3, 600)


@pytest.mark.asyncio
async def test_suspicious_values_are_flagged(importer):
    await importer.portfolio_repo.record_buy("0050", 1000, 60)
    text = format_plan(await importer.build_plan(one(
        dict(ticker="0050", name="台積電", shares=100, average_cost=90),
    )))
    for expected in ("與截圖的「台積電」不同", "股數變少", "成本變動超過 20%", "以「股」計算"):
        assert expected in text


@pytest.mark.asyncio
async def test_non_holdings_image(importer):
    with pytest.raises(NotHoldingsImage):
        await importer.build_plan([HoldingsScreenshot(is_holdings=False)])


# --- LINE 流程 -----------------------------------------------------------

@pytest.fixture
def service(tmp_path, importer):
    svc = LineBotService(
        JsonConfigRepository(str(tmp_path / "assets.json")), importer.portfolio_repo,
        MemorySessionRepository(), holdings_importer=importer,
    )
    svc.reply_message = MagicMock()
    svc.push_text = AsyncMock()
    svc._is_user_authorized = MagicMock(return_value=True)
    svc._download_image_sync = MagicMock(return_value=b"\x89PNG...")
    importer.read_image = MagicMock(return_value=shot(
        dict(ticker="00878", name="國泰永續高股息", shares=1230, unit="股", average_cost=22.5)))
    return svc


def text_event(text):
    return SimpleNamespace(source=SimpleNamespace(user_id="U1"), reply_token="r", message=SimpleNamespace(text=text))


def image_event(index=None, total=None, msg_id="123"):
    image_set = SimpleNamespace(id="S", index=index, total=total) if total else None
    return SimpleNamespace(source=SimpleNamespace(user_id="U1"), reply_token="r",
                           message=SimpleNamespace(id=msg_id, image_set=image_set))


@pytest.mark.asyncio
@pytest.mark.parametrize("reply,written", [("確認", True), ("取消", False)])
async def test_import_writes_only_after_confirm(service, reply, written):
    assert await service.process_holdings_images("U1", ["123"])
    assert await service.portfolio_repo.get_all() == []
    await service._handle_text_message(text_event(reply), {})
    assert bool(await service.portfolio_repo.get_by_ticker("00878")) is written
    assert await service.session_repo.get_session("U1") is None


@pytest.mark.asyncio
async def test_expired_import_is_rejected(service):
    await service.process_holdings_images("U1", ["123"])
    session = await service.session_repo.get_session("U1")
    session.extra_data["created_at"] = time.time() - 3601
    await service.session_repo.save_session(session)
    await service._handle_text_message(text_event("確認"), {})
    assert await service.portfolio_repo.get_all() == []


@pytest.mark.asyncio
async def test_unauthorized_user_cannot_import(service):
    service._is_user_authorized.return_value = False
    service.task_dispatcher.dispatch = AsyncMock()
    await service._handle_image_message(image_event())
    assert not await service.process_holdings_images("U1", ["123"])
    service.task_dispatcher.dispatch.assert_not_called()
    service._download_image_sync.assert_not_called()


# --- 多張截圖 -------------------------------------------------------------

A = dict(ticker="00878", shares=1000, unit="股", average_cost=22)
B = dict(ticker="0050", shares=100, unit="股", average_cost=80)
C = dict(ticker="2330", shares=8, unit="股", average_cost=1050)


@pytest.mark.asyncio
async def test_scrolled_overlap_counts_once(importer):
    plan = await importer.build_plan([shot(A, B), shot(B, C)])
    assert {c.ticker: c.shares for c in plan.changes} == {"00878": 1000, "0050": 100, "2330": 8}
    assert plan.overlapped == ["0050"]


@pytest.mark.asyncio
async def test_different_brokers_are_summed_with_warning(importer):
    plan = await importer.build_plan([shot(B), shot({**B, "shares": 300, "average_cost": 90})])
    c = plan.changes[0]
    assert (c.shares, c.average_cost) == (400, Decimal("87.5"))
    assert any("已相加" in w for w in c.warnings)


@pytest.mark.asyncio
async def test_lots_within_image_overlapping_next_image(importer):
    """第一張有整股與零股兩列，第二張只重疊到零股那列：總數不變，也不該提醒相加。"""
    lot = {**B, "shares": 1, "unit": "張"}
    c = (await importer.build_plan([shot(lot, B), shot(B)])).changes[0]
    assert c.shares == 1100 and c.warnings == []


@pytest.mark.asyncio
async def test_row_cut_at_edge_uses_the_complete_one(importer):
    plan = await importer.build_plan([shot(A, {**B, "shares": None}), shot(B)])
    assert {c.ticker: c.shares for c in plan.changes} == {"00878": 1000, "0050": 100}
    assert plan.skipped == []


@pytest.mark.asyncio
async def test_images_sent_together_are_dispatched_once_in_order(service):
    service.task_dispatcher.dispatch = AsyncMock()
    for index, msg_id in ((2, "12"), (3, "13"), (3, "13"), (1, "11")):  # 順序不固定，且有重送
        await service._handle_image_message(image_event(index, 3, msg_id))
    service.task_dispatcher.dispatch.assert_awaited_once()
    assert service.task_dispatcher.dispatch.call_args.kwargs["extra"] == {"message_ids": "11,12,13"}
    assert service.reply_message.call_count == 1


@pytest.mark.asyncio
async def test_too_many_images_are_rejected(service):
    service.task_dispatcher.dispatch = AsyncMock()
    for i in range(1, 12):
        await service._handle_image_message(image_event(i, 11, str(i)))
    service.task_dispatcher.dispatch.assert_not_called()
    assert service.reply_message.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrent", [True, False])
async def test_images_sent_separately_are_merged(service, concurrent):
    rows = iter([shot(A, B), shot(B, C)])
    service.holdings_importer.read_image = MagicMock(side_effect=lambda *_: next(rows))
    jobs = [service.process_holdings_images("U1", [m]) for m in ("1", "2")]
    if concurrent:
        await asyncio.gather(*jobs)
    else:
        for job in jobs:
            await job
    assert "已合併 2 張" in service.push_text.call_args.args[0]
    await service._handle_text_message(text_event("確認"), {})
    assert {h.ticker: h.shares for h in await service.portfolio_repo.get_all()} == {"00878": 1000, "0050": 100, "2330": 8}


@pytest.mark.asyncio
async def test_one_bad_image_does_not_block_the_rest(service):
    def read(image, _mime):
        if image == b"2":
            raise RuntimeError("boom")
        return shot(A)

    service._download_image_sync = MagicMock(side_effect=lambda m: m.encode())
    service.holdings_importer.read_image = MagicMock(side_effect=read)
    assert await service.process_holdings_images("U1", ["1", "2"])
    text = service.push_text.call_args.args[0]
    assert "第 2 張辨識失敗" in text and "00878" in text


@pytest.mark.asyncio
async def test_failed_later_image_keeps_previous_preview(service):
    await service.process_holdings_images("U1", ["1"])
    service.holdings_importer.read_image = MagicMock(side_effect=RuntimeError("boom"))
    assert not await service.process_holdings_images("U1", ["2"])
    assert "仍可回覆「確認」" in service.push_text.call_args.args[0]
    await service._handle_text_message(text_event("確認"), {})
    assert (await service.portfolio_repo.get_by_ticker("00878")).shares == 1230
