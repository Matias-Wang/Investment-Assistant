"""看板相關端點：盤後快照與 Podcast 輪詢的觸發器，以及看板網頁。"""

from __future__ import annotations

import hashlib
import hmac
import time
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


# --- 簽章連結 -----------------------------------------------------------
# LINE 會用 App 內建的瀏覽器開連結，它和 Safari／Chrome 不共用 Cookie，
# 所以推播裡只放 /dashboard（靠 Cookie 登入）在手機上一定會 401。
# 改成推播時附上「有效期限＋HMAC 簽章」的短期存取碼：
#   * 推播內容不含 DASHBOARD_KEY 本身，聊天紀錄外流也只在期限內有效
#   * 開啟後同樣改存 Cookie，並把存取碼從網址拿掉
ACCESS_TOKEN_DAYS = 7
COOKIE_DAYS = 30


def _sign(exp: int) -> str:
    msg = f"dashboard:{exp}".encode()
    return hmac.new(settings.DASHBOARD_KEY.encode(), msg, hashlib.sha256).hexdigest()[:32]


def make_access_token(days: int = ACCESS_TOKEN_DAYS, now: Optional[float] = None) -> str:
    exp = int((now if now is not None else time.time()) + days * 86400)
    return f"{exp}.{_sign(exp)}"


def _token_ok(token: Optional[str], now: Optional[float] = None) -> bool:
    if not settings.DASHBOARD_KEY or not token or "." not in token:
        return False
    exp_s, sig = token.split(".", 1)
    if not exp_s.isdigit() or int(exp_s) < (now if now is not None else time.time()):
        return False
    return hmac.compare_digest(sig, _sign(int(exp_s)))


def build_dashboard_link(base_url: str, anchor: str = "") -> str:
    """給推播用的看板連結：帶短期存取碼，手機上的 LINE 內建瀏覽器也能直接開。"""
    if not base_url or not settings.DASHBOARD_KEY:
        return ""
    url = f"{base_url.rstrip('/')}/dashboard?t={make_access_token()}"
    return f"{url}#{anchor}" if anchor else url


_DENIED_HTML = """<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>看板需要登入</title></head>
<body style="font-family:-apple-system,'PingFang TC',sans-serif;padding:24px;line-height:1.6">
<h2>看板需要登入</h2>
<p>這個連結已過期，或這個瀏覽器還沒登入過看板。</p>
<p>請改用最新一則 LINE 推播裡的連結，或用 .env 裡的 DASHBOARD_URL 開啟。</p>
</body></html>"""


@router.get("/dashboard", response_class=HTMLResponse)
async def dashboard(
    request: Request,
    key: Optional[str] = None,
    t: Optional[str] = None,
    dash_key: Optional[str] = Cookie(None),
):
    """看板網頁。用 ?key=<DASHBOARD_KEY> 或推播裡的 ?t=<存取碼> 開啟，之後記在 Cookie 30 天。"""
    _require_services(request)
    if not settings.DASHBOARD_KEY:
        raise HTTPException(status_code=503, detail="DASHBOARD_KEY is not configured")
    if key is not None or t is not None:
        if not (_key_ok(key) or _token_ok(t)):
            return HTMLResponse(_DENIED_HTML, status_code=401)
        # 把密鑰或存取碼從網址拿掉，避免留在瀏覽紀錄或被分享出去；
        # 網址的 #片段 瀏覽器會自動沿用，所以仍會捲到對應單集
        resp = RedirectResponse(url="/dashboard", status_code=303)
        resp.set_cookie(
            COOKIE_NAME, make_access_token(days=COOKIE_DAYS), max_age=COOKIE_DAYS * 86400, httponly=True,
            secure=settings.APP_ENV.lower() == "production", samesite="lax",
        )
        return resp
    # Cookie 存的是簽章存取碼；舊版存的是原始密鑰，也繼續接受
    if not (_token_ok(dash_key) or _key_ok(dash_key)):
        return HTMLResponse(_DENIED_HTML, status_code=401)

    repo = request.app.state.watch_repo
    snapshots = await repo.latest_snapshots()
    episodes = await repo.list_episodes(limit=30)
    mentions = await repo.list_mentions([e.id for e in episodes if e.status == "done"])
    html = render_dashboard(snapshots, episodes, mentions)
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})
