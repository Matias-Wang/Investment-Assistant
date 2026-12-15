"""看板相關端點：盤後快照與 Podcast 輪詢的觸發器，以及看板網頁。"""

from __future__ import annotations

import hmac
from typing import Optional

from fastapi import APIRouter, Cookie, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from app.controllers.api_controller import verify_admin
from app.core.config import settings
from app.watch.dashboard import render_dashboard

router = APIRouter(tags=["Watch Dashboard"])

COOKIE_NAME = "dash_key"


def _require_services(request: Request):
    if not getattr(request.app.state, "watch_repo", None):
        raise HTTPException(status_code=503, detail="Watch dashboard is disabled")


@router.post("/api/trigger/watch-snapshot", dependencies=[Depends(verify_admin)])
async def trigger_watch_snapshot(request: Request, market: str = "all"):
    """盤後快照。market：tw（14:30）、us（06:00）或 all。"""
    _require_services(request)
    if market not in ("tw", "us", "all"):
        raise HTTPException(status_code=422, detail="market 必須是 tw、us 或 all")
    snaps = await request.app.state.snapshot_service.capture_market(market)
    return {"market": market, "count": len(snaps), "targets": [s.target_key for s in snaps]}


@router.post("/api/trigger/podcast-poll", dependencies=[Depends(verify_admin)])
async def trigger_podcast_poll(request: Request):
    """檢查 RSS；有新單集就啟動轉錄 Job。"""
    _require_services(request)
    return await request.app.state.podcast_pipeline.poll_and_trigger()


def _key_ok(given: Optional[str]) -> bool:
    return bool(settings.DASHBOARD_KEY and given and hmac.compare_digest(given, settings.DASHBOARD_KEY))


@router.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request, key: Optional[str] = None, dash_key: Optional[str] = Cookie(None)):
    """看板網頁。第一次用 /dashboard?key=... 開啟，之後記在 Cookie（30 天）。"""
    _require_services(request)
    if not settings.DASHBOARD_KEY:
        raise HTTPException(status_code=503, detail="DASHBOARD_KEY is not configured")
    if key is not None:
        if not _key_ok(key):
            raise HTTPException(status_code=401, detail="Invalid key")
        # 把密鑰從網址拿掉，避免留在瀏覽紀錄或被分享出去
        resp = RedirectResponse(url="/dashboard", status_code=303)
        resp.set_cookie(
            COOKIE_NAME, key, max_age=30 * 86400, httponly=True,
            secure=settings.APP_ENV.lower() == "production", samesite="lax",
        )
        return resp
    if not _key_ok(dash_key):
        raise HTTPException(status_code=401, detail="請用 /dashboard?key=<DASHBOARD_KEY> 開啟")

    repo = request.app.state.watch_repo
    snapshots = await repo.latest_snapshots()
    episodes = await repo.list_episodes(limit=30)
    mentions = await repo.list_mentions([e.id for e in episodes if e.status == "done"])
    html = render_dashboard(snapshots, episodes, mentions)
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})
