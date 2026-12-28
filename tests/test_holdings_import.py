"""庫存截圖更新持股：查核、差異比對、確認後寫入。Gemini 與網路一律以替身取代。"""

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


@pytest.fixture
def importer(tmp_path):
    imp = HoldingsImporter(JsonPortfolioRepository(str(tmp_path / "assets.json")))
    imp._official_names = AsyncMock(return_value=OFFICIAL)
    return imp


@pytest.mark.asyncio
async def test_new_and_updated_holdings(importer):
    await importer.portfolio_repo.record_buy("00878", 1000, 22)
    await importer.portfolio_repo.record_buy("2330", 8, 1050)
    plan = await importer.build_plan(shot(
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
    plan = await importer.build_plan(shot(dict(name=name, shares=10, unit="股", average_cost=50)))
    assert [c.ticker for c in plan.changes] == [ticker]


@pytest.mark.asyncio
async def test_ambiguous_name_is_skipped(importer):
    plan = await importer.build_plan(shot(dict(name="元大", shares=10, unit="股", average_cost=50)))
    assert plan.changes == [] and "認不出代號" in plan.skipped[0]


@pytest.mark.asyncio
async def test_lots_and_odd_lots_are_merged(importer):
    plan = await importer.build_plan(shot(
        dict(ticker="0050", shares=1, unit="張", average_cost=80),
        dict(ticker="0050", shares=1000, unit="股", total_cost=90000),
    ))
    assert (plan.changes[0].shares, plan.changes[0].average_cost) == (2000, 85)


@pytest.mark.asyncio
async def test_partially_unreadable_ticker_is_not_updated(importer):
    plan = await importer.build_plan(shot(
        dict(ticker="0050", shares=1, unit="張", average_cost=80),
        dict(ticker="0050", shares=None, unit="股", average_cost=90),
    ))
    assert plan.changes == [] and any("整檔不更新" in s for s in plan.skipped)


@pytest.mark.asyncio
async def test_us_holding_with_twd_cost(importer):
    row = dict(ticker="QQQ", shares=3, unit="股", average_cost=19000, currency="TWD")
    assert (await importer.build_plan(shot(row))).changes == []
    await importer.portfolio_repo.record_buy("QQQ", 2, 600)
    change = (await importer.build_plan(shot(row))).changes[0]
    assert (change.shares, change.average_cost) == (3, 600)


@pytest.mark.asyncio
async def test_suspicious_values_are_flagged(importer):
    await importer.portfolio_repo.record_buy("0050", 1000, 60)
    text = format_plan(await importer.build_plan(shot(
        dict(ticker="0050", name="台積電", shares=100, average_cost=90),
    )))
    for expected in ("與截圖的「台積電」不同", "股數變少", "成本變動超過 20%", "以「股」計算"):
        assert expected in text


@pytest.mark.asyncio
async def test_non_holdings_image(importer):
    with pytest.raises(NotHoldingsImage):
        await importer.build_plan(HoldingsScreenshot(is_holdings=False))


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


def image_event(index=None, total=None):
    image_set = SimpleNamespace(index=index, total=total) if total else None
    return SimpleNamespace(source=SimpleNamespace(user_id="U1"), reply_token="r",
                           message=SimpleNamespace(id="123", image_set=image_set))


@pytest.mark.asyncio
@pytest.mark.parametrize("reply,written", [("確認", True), ("取消", False)])
async def test_import_writes_only_after_confirm(service, reply, written):
    assert await service.process_holdings_image("U1", "123")
    assert await service.portfolio_repo.get_all() == []
    await service._handle_text_message(text_event(reply), {})
    assert bool(await service.portfolio_repo.get_by_ticker("00878")) is written
    assert await service.session_repo.get_session("U1") is None


@pytest.mark.asyncio
async def test_expired_import_is_rejected(service):
    await service.process_holdings_image("U1", "123")
    session = await service.session_repo.get_session("U1")
    session.extra_data["created_at"] = time.time() - 3601
    await service.session_repo.save_session(session)
    await service._handle_text_message(text_event("確認"), {})
    assert await service.portfolio_repo.get_all() == []


@pytest.mark.asyncio
async def test_failed_second_image_clears_previous_pending(service):
    await service.process_holdings_image("U1", "123")
    service.holdings_importer.read_image.side_effect = RuntimeError("boom")
    assert not await service.process_holdings_image("U1", "124")
    assert await service.session_repo.get_session("U1") is None
    assert "辨識失敗" in service.push_text.call_args.args[0]


@pytest.mark.asyncio
async def test_unauthorized_user_cannot_import(service):
    service._is_user_authorized.return_value = False
    service.task_dispatcher.dispatch = AsyncMock()
    await service._handle_image_message(image_event())
    assert not await service.process_holdings_image("U1", "123")
    service.task_dispatcher.dispatch.assert_not_called()
    service._download_image_sync.assert_not_called()


@pytest.mark.asyncio
async def test_image_dispatch_and_multi_image_guard(service):
    service.task_dispatcher.dispatch = AsyncMock()
    await service._handle_image_message(image_event(1, 2))
    await service._handle_image_message(image_event(2, 2))
    service.task_dispatcher.dispatch.assert_not_called()
    assert service.reply_message.call_count == 1

    await service._handle_image_message(image_event())
    assert service.task_dispatcher.dispatch.call_args.kwargs["extra"] == {"message_id": "123"}
