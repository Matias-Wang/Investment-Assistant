"""看板網頁（伺服器端產生的單頁 HTML，不需前端建置）。

上半部：每檔標的一張卡片（收盤、漲跌、20MA、近期新聞、近 30 天被提到幾次）。
下半部：Podcast 命中時間軸，點時間碼直接從那一秒播放原音，方便 10 秒內回頭驗證。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from html import escape
from typing import Dict, List
from zoneinfo import ZoneInfo

from app.watch.models import Episode, MarketSnapshot, Mention
from app.watch.podcast_pipeline import format_timecode
from app.watch.watchlist import WATCH_TARGETS

TAIPEI = ZoneInfo("Asia/Taipei")


def _fmt_num(v, digits: int = 2) -> str:
    if v is None:
        return "—"
    return f"{v:,.{digits}f}"


def _fmt_volume(v) -> str:
    if not v:
        return "—"
    for unit, size in (("億", 1e8), ("萬", 1e4)):
        if v >= size:
            return f"{v / size:,.1f}{unit}"
    return f"{v:,.0f}"


def _local(iso: str, fmt: str = "%m/%d %H:%M") -> str:
    try:
        return datetime.fromisoformat(iso).astimezone(TAIPEI).strftime(fmt)
    except (TypeError, ValueError):
        return iso or ""


def _target_card(t, snap: MarketSnapshot | None, counts: Dict[str, int]) -> str:
    if snap:
        chg = snap.change_pct
        # 台灣習慣：紅漲綠跌
        cls = "up" if chg and chg > 0 else "down" if chg and chg < 0 else "flat"
        chg_txt = "—" if chg is None else f"{chg:+.2f}%"
        above = ""
        if snap.close and snap.sma20:
            above = "站上 20MA" if snap.close >= snap.sma20 else "跌破 20MA"
        news = "".join(
            f'<li><a href="{escape(n.link or "#")}" target="_blank" rel="noopener">{escape(n.title)}</a>'
            f'<span class="muted"> · {escape(n.publisher or "")}</span></li>'
            for n in snap.news
        ) or '<li class="muted">近 3 日沒有抓到新聞</li>'
        body = f"""
        <div class="price"><span class="close">{_fmt_num(snap.close)}</span>
          <span class="chg {cls}">{chg_txt}</span></div>
        <div class="meta">20MA {_fmt_num(snap.sma20)} · {above} · 量 {_fmt_volume(snap.volume)}</div>
        <div class="meta muted">資料日 {escape(snap.trade_date)} · 更新 {_local(snap.captured_at)}</div>
        <ul class="news">{news}</ul>"""
    else:
        body = '<div class="muted">尚未有盤後快照</div>'
    d, i = counts.get(f"{t.key}:direct", 0), counts.get(f"{t.key}:indirect", 0)
    return f"""
    <section class="card" data-target="{escape(t.key)}">
      <header><h2>{escape(t.name)}</h2><span class="tag">{escape(t.yf_symbol)}</span></header>
      {body}
      <button class="pod" onclick="filterTarget('{escape(t.key)}')">
        近 30 天 Podcast：直接 {d} · 間接 {i}</button>
    </section>"""


def _mention_row(m: Mention, audio_id: str) -> str:
    rel = "直接" if m.relation == "direct" else "間接"
    conf = "轉寫可靠" if m.confidence == "reliable" else "AI 推測"
    return f"""
      <li class="mention" data-target="{escape(m.target_key)}">
        <button class="tc" onclick="seek('{audio_id}', {m.start})">▶ {format_timecode(m.start)}</button>
        <span class="badge {escape(m.relation)}">{rel}</span>
        <span class="badge {escape(m.confidence)}" title="{escape(m.reason)}">{conf}</span>
        <b>{escape(m.target_name)}</b>
        <span class="muted">對到「{escape(m.matched_term)}」</span>
        <div class="quote">{escape(m.quote)}</div>
      </li>"""


def _episode_block(ep: Episode, mentions: List[Mention]) -> str:
    audio_id = f"audio-{ep.id}"
    status = {
        "pending": "等待轉錄", "processing": "轉錄中", "failed": "處理失敗", "skipped": "上線前的舊單集，未處理",
    }.get(ep.status, "")
    summaries = "".join(
        f'<li><b>{escape(next((t.name for t in WATCH_TARGETS if t.key == s.target_key), s.target_key))}</b>'
        f'<span class="stance">{escape(s.stance)}</span>{escape(s.summary)}</li>'
        for s in ep.summaries
    )
    rows = "".join(_mention_row(m, audio_id) for m in sorted(mentions, key=lambda m: m.start))
    if ep.status == "done" and not rows:
        rows = '<li class="muted">這集沒有提到追蹤標的</li>'
    title = escape(ep.title)
    if ep.link:
        title = f'<a href="{escape(ep.link)}" target="_blank" rel="noopener">{title}</a>'
    return f"""
    <article class="episode" id="ep-{escape(ep.id)}">
      <header>
        <span class="show">{escape(ep.show_name)}</span>
        <h3>{title}</h3>
        <span class="muted">{_local(ep.published_at)}{(' · ' + status) if status else ''}</span>
      </header>
      <audio id="{audio_id}" controls preload="none" src="{escape(ep.audio_url)}"></audio>
      {f'<ul class="summaries">{summaries}</ul>' if summaries else ''}
      <ul class="mentions">{rows}</ul>
    </article>"""


def render_dashboard(
    snapshots: Dict[str, MarketSnapshot],
    episodes: List[Episode],
    mentions: List[Mention],
) -> str:
    by_ep: Dict[str, List[Mention]] = {}
    for m in mentions:
        by_ep.setdefault(m.episode_id, []).append(m)

    cutoff = datetime.now(timezone.utc) - timedelta(days=30)
    recent_ids = {e.id for e in episodes if datetime.fromisoformat(e.published_at) >= cutoff}
    counts: Dict[str, int] = {}
    for m in mentions:
        if m.episode_id in recent_ids:
            k = f"{m.target_key}:{m.relation}"
            counts[k] = counts.get(k, 0) + 1

    cards = "".join(_target_card(t, snapshots.get(t.key), counts) for t in WATCH_TARGETS)
    eps = "".join(_episode_block(e, by_ep.get(e.id, [])) for e in episodes if e.status != "skipped")
    eps = eps or '<p class="muted">還沒有處理過的單集</p>'
    chips = "".join(
        f'<button class="chip" data-key="{escape(t.key)}" onclick="filterTarget(\'{escape(t.key)}\')">{escape(t.name)}</button>'
        for t in WATCH_TARGETS
    )
    now = datetime.now(TAIPEI).strftime("%Y-%m-%d %H:%M")

    return f"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>股票市場觀察看板</title>
<style>
:root {{ --bg:#f6f7f9; --card:#fff; --fg:#1d2329; --muted:#6b7480; --line:#e3e6ea;
  --up:#d6343c; --down:#1f9d55; --accent:#2f6fde; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#14171b; --card:#1d2126; --fg:#e7eaee;
  --muted:#9aa3ad; --line:#2d333a; --up:#ff6b6b; --down:#4cd08a; --accent:#6aa0ff; }} }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font:15px/1.55 -apple-system,"PingFang TC","Noto Sans TC",sans-serif; background:var(--bg); color:var(--fg); }}
main {{ max-width:1120px; margin:0 auto; padding:20px 16px 60px; }}
h1 {{ font-size:22px; margin:0 0 4px; }} h2 {{ font-size:17px; margin:0; }} h3 {{ font-size:16px; margin:2px 0; }}
a {{ color:var(--accent); text-decoration:none; }}
.muted {{ color:var(--muted); font-size:13px; }}
.note {{ background:var(--card); border:1px solid var(--line); border-radius:8px; padding:8px 12px; margin:12px 0 18px; font-size:13px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(250px,1fr)); gap:12px; }}
.card, .episode {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; }}
.card header {{ display:flex; justify-content:space-between; align-items:center; }}
.tag {{ font-size:12px; color:var(--muted); }}
.price {{ margin:8px 0 2px; }} .close {{ font-size:24px; font-weight:600; }}
.chg {{ margin-left:8px; font-weight:600; }} .up {{ color:var(--up); }} .down {{ color:var(--down); }} .flat {{ color:var(--muted); }}
.meta {{ font-size:13px; }}
.news {{ padding-left:18px; margin:8px 0; font-size:13px; }} .news li {{ margin:3px 0; }}
.pod {{ width:100%; border:1px solid var(--line); background:transparent; color:var(--fg); border-radius:6px; padding:6px; cursor:pointer; }}
.filters {{ margin:26px 0 10px; display:flex; gap:6px; flex-wrap:wrap; align-items:center; }}
.chip {{ border:1px solid var(--line); background:var(--card); color:var(--fg); border-radius:999px; padding:4px 12px; cursor:pointer; }}
.chip.on {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
.episode {{ margin-bottom:12px; }} .show {{ font-size:12px; color:var(--accent); font-weight:600; }}
audio {{ width:100%; margin:8px 0; }}
.summaries, .mentions {{ list-style:none; padding:0; margin:6px 0; }}
.summaries li {{ font-size:14px; margin:4px 0; }}
.stance {{ margin:0 6px; font-size:12px; border:1px solid var(--line); border-radius:4px; padding:0 4px; }}
.mention {{ border-top:1px solid var(--line); padding:8px 0; }}
.tc {{ font:inherit; font-variant-numeric:tabular-nums; border:0; background:var(--accent); color:#fff; border-radius:4px; padding:1px 8px; cursor:pointer; }}
.badge {{ font-size:12px; border-radius:4px; padding:1px 6px; margin-left:4px; }}
.badge.direct {{ background:#2f6fde22; color:var(--accent); }} .badge.indirect {{ background:#8881; color:var(--muted); }}
.badge.reliable {{ background:#1f9d5522; color:var(--down); }} .badge.inferred {{ background:#e0a00022; color:#c08000; }}
.quote {{ font-size:14px; margin-top:4px; color:var(--muted); }}
</style></head>
<body><main>
<h1>股票市場觀察看板</h1>
<div class="muted">更新於 {now}（台北時間）</div>
<div class="note">只整理資訊、輔助追蹤，不提供投資建議，也沒有任何下單功能。
Podcast 命中分「轉寫可靠」與「AI 推測」：推測的命中請點時間碼聽原音確認。</div>
<div class="grid">{cards}</div>
<div class="filters"><b>Podcast 命中</b>
  <button class="chip on" data-key="" onclick="filterTarget('')">全部</button>{chips}</div>
{eps}
</main>
<script>
function seek(id, t) {{
  const a = document.getElementById(id);
  const go = () => {{ a.currentTime = t; a.play(); }};
  if (a.readyState >= 1) go(); else {{ a.addEventListener('loadedmetadata', go, {{once:true}}); a.load(); }}
}}
function filterTarget(key) {{
  document.querySelectorAll('.chip').forEach(c => c.classList.toggle('on', c.dataset.key === key));
  document.querySelectorAll('.mention').forEach(m => m.style.display = (!key || m.dataset.target === key) ? '' : 'none');
  document.querySelectorAll('.episode').forEach(ep => {{
    const any = !key || ep.querySelector('.mention[data-target="' + key + '"]');
    ep.style.display = any ? '' : 'none';
  }});
  if (key) document.querySelector('.filters').scrollIntoView({{behavior:'smooth'}});
}}
</script>
</body></html>"""
