"""看板模組：命中比對、RSS 解析、AI 整理的邊界、處理流程與看板網頁。"""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import settings
from app.watch import transcriber as transcriber_mod
from app.watch.dashboard import render_dashboard
from app.watch.feeds import PodcastFeed, parse_feed
from app.watch.matcher import match_segments
from app.watch.models import Episode, EpisodeSummary, MarketSnapshot, Mention, TranscriptSegment
from app.watch.podcast_pipeline import PodcastPipeline, build_line_message, format_timecode
from app.watch.repository import JsonWatchRepository
from app.watch.summarizer import _Review, _TargetReview, apply_review, build_prompt


def seg(start, text, logprob=-0.2, no_speech=0.01):
    return TranscriptSegment(start=start, end=start + 5, text=text, avg_logprob=logprob, no_speech_prob=no_speech)


# ---------- 命中比對 ----------

def test_direct_alias_is_reliable():
    ms = match_segments("e1", [seg(12.3, "今天來聊台積電的法說會")])
    assert len(ms) == 1
    m = ms[0]
    assert (m.target_key, m.relation, m.confidence) == ("2330", "direct", "reliable")
    assert m.matched_term == "台積電"  # 長詞優先於「台積」
    assert m.start == 12.3


def test_homophone_is_inferred():
    ms = match_segments("e1", [seg(0, "光生最近營收不錯")])
    assert ms[0].target_key == "6442"
    assert ms[0].confidence == "inferred"
    assert "光生" in ms[0].reason


def test_low_confidence_segment_is_inferred():
    ms = match_segments("e1", [seg(0, "光聖這季", logprob=-1.2)])
    assert ms[0].confidence == "inferred"


def test_supply_chain_is_indirect():
    ms = match_segments("e1", [seg(0, "CPO 明年放量")])
    assert [(m.target_key, m.relation) for m in ms] == [("6442", "indirect")]


def test_direct_hit_suppresses_indirect_in_same_segment():
    ms = match_segments("e1", [seg(0, "光聖受惠 CPO")])
    assert [(m.target_key, m.relation) for m in ms] == [("6442", "direct")]


def test_etf_not_expanded_to_constituents():
    # 講蘋果不算 QQQ 命中（ETF 只認本身）
    ms = match_segments("e1", [seg(0, "蘋果新手機賣得不錯")])
    assert all(m.target_key != "QQQ" for m in ms)
    ms = match_segments("e1", [seg(0, "我定期定額 qqq")])
    assert ms[0].target_key == "QQQ" and ms[0].relation == "direct"


def test_ascii_alias_needs_word_boundary():
    assert match_segments("e1", [seg(0, "早餐吃了 EGG 跟 23300 元")]) == []
    assert match_segments("e1", [seg(0, "GG 又漲了")])[0].target_key == "2330"


def test_nearby_hits_merge_and_upgrade_confidence():
    segments = [seg(100, "台機電"), seg(110, "台積電")]
    ms = match_segments("e1", segments)
    assert len(ms) == 1
    assert ms[0].start == 100 and ms[0].confidence == "reliable"


def test_far_apart_hits_stay_separate():
    ms = match_segments("e1", [seg(0, "台積電"), seg(600, "台積電")])
    assert [m.start for m in ms] == [0, 600]


# ---------- RSS ----------

RSS = b"""<?xml version="1.0"?>
<rss xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"><channel><title>t</title>
<item><title>EP2</title><guid>g2</guid><pubDate>Sat, 12 Dec 2026 06:32:25 GMT</pubDate>
<enclosure url="https://a/2.mp3" type="audio/mpeg"/><itunes:duration>00:51:33</itunes:duration></item>
<item><title>EP1</title><guid>g1</guid><pubDate>Wed, 09 Dec 2026 07:40:00 GMT</pubDate>
<enclosure url="https://a/1.mp3"/><itunes:duration>3066</itunes:duration></item>
<item><title>no audio</title><guid>g0</guid></item>
</channel></rss>"""


def test_parse_feed():
    eps = parse_feed(PodcastFeed("gooaye", "股癌", "x"), RSS)
    assert [e.title for e in eps] == ["EP2", "EP1"]
    assert eps[0].duration_seconds == 3093 and eps[1].duration_seconds == 3066
    assert eps[0].id.startswith("gooaye-") and eps[0].id != eps[1].id


# ---------- AI 整理的邊界 ----------

def _m(key, conf, start=0):
    return Mention(episode_id="e", target_key=key, target_name=key, relation="direct",
                   confidence=conf, matched_term="x", start=start, quote="q")


def test_ai_can_only_reject_inferred_and_cannot_invent_targets():
    reliable, inferred = _m("2330", "reliable"), _m("2330", "inferred", 50)
    _, by_id = build_prompt("股癌", "EP", [reliable, inferred])
    review = _Review(targets=[
        _TargetReview(target_key="2330", summary="談法說", stance="看多", rejected_ids=[0, 1]),
        _TargetReview(target_key="FAKE", summary="亂寫", stance="看多"),
    ])
    kept, summaries = apply_review([reliable, inferred], by_id, review)
    assert kept == [reliable]                       # 可靠的不能被 AI 推翻
    assert [s.target_key for s in summaries] == ["2330"]


def test_summary_dropped_when_all_mentions_rejected():
    inferred = _m("6442", "inferred")
    _, by_id = build_prompt("股癌", "EP", [inferred])
    review = _Review(targets=[_TargetReview(target_key="6442", summary="s", stance="亂填", rejected_ids=[0])])
    kept, summaries = apply_review([inferred], by_id, review)
    assert kept == [] and summaries == []


def test_summarizer_without_key_keeps_everything(monkeypatch):
    from app.watch.summarizer import MentionSummarizer

    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    ms = [_m("2330", "inferred")]
    assert MentionSummarizer().review("s", "t", ms) == (ms, [])


# ---------- 處理流程 ----------

class FakeTranscriber:
    def transcribe(self, path):
        return [seg(65, "台積電法說會"), seg(300, "光生不錯")]


class NoopSummarizer:
    def review(self, show, title, mentions):
        return mentions, [EpisodeSummary(target_key="2330", summary="談法說", stance="中性")]


class FakeLine:
    def __init__(self):
        self.sent = []

    async def push_text(self, text, target_user_id=None):
        self.sent.append(text)


def _episode(eid="ep1", days_ago=0):
    return Episode(id=eid, feed_key="gooaye", show_name="股癌", guid=eid, title="EP1",
                   audio_url="https://a/1.mp3",
                   published_at=(datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat())


def test_process_episode_end_to_end(tmp_path, monkeypatch):
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"x")
    monkeypatch.setattr(transcriber_mod, "download_audio", lambda url: str(audio))
    repo = JsonWatchRepository(str(tmp_path / "w.json"))
    line = FakeLine()
    pipe = PodcastPipeline(repo, transcriber_factory=FakeTranscriber, summarizer=NoopSummarizer(), line_service=line)

    async def run():
        ep = _episode()
        await repo.upsert_episode(ep)
        done = await pipe.process_pending()
        return done, await repo.list_mentions([ep.id])

    done, mentions = asyncio.run(run())
    assert done[0].status == "done" and done[0].mention_count == 2
    assert {(m.target_key, m.confidence) for m in mentions} == {("2330", "reliable"), ("6442", "inferred")}
    assert not audio.exists()                       # 暫存音檔要清掉
    assert "台積電" in line.sent[0] and "1:05" in line.sent[0] and "非投資建議" in line.sent[0]


def test_failed_episode_retries_then_gives_up(tmp_path, monkeypatch):
    def boom(url):
        raise IOError("下載失敗")

    monkeypatch.setattr(transcriber_mod, "download_audio", boom)
    repo = JsonWatchRepository(str(tmp_path / "w.json"))
    pipe = PodcastPipeline(repo, transcriber_factory=FakeTranscriber, summarizer=NoopSummarizer())

    async def run():
        await repo.upsert_episode(_episode())
        for _ in range(3):
            await pipe.process_pending()
        return await repo.get_episode("ep1")

    ep = asyncio.run(run())
    assert ep.status == "failed" and ep.attempts == 3 and "下載失敗" in ep.error


def test_poll_skips_old_episodes_on_first_run(tmp_path, monkeypatch):
    from app.watch import podcast_pipeline as pp

    async def fake_fetch(feed, limit=5):
        return [_episode("new", 1), _episode("old", 30)]

    monkeypatch.setattr(pp, "fetch_feed", fake_fetch)
    repo = JsonWatchRepository(str(tmp_path / "w.json"))
    pipe = PodcastPipeline(repo, feeds=[PodcastFeed("gooaye", "股癌", "x")])

    async def run():
        first = await pipe.poll()
        second = await pipe.poll()
        return first, second, await repo.get_episode("old")

    first, second, old = asyncio.run(run())
    assert [e.id for e in first] == ["new"]
    assert second == []                             # 看過的不再重複排入
    assert old.status == "skipped"


def test_format_timecode():
    assert format_timecode(65) == "1:05"
    assert format_timecode(3725) == "1:02:05"


def test_line_message_marks_indirect_only():
    ep = _episode()
    m = Mention(episode_id="ep1", target_key="6442", target_name="光聖", relation="indirect",
                confidence="reliable", matched_term="CPO", start=10, quote="q")
    text = build_line_message(ep, [m], "https://x/dashboard")
    assert "光聖：間接相關" in text and "https://x/dashboard" in text


# ---------- 看板 ----------

def _snap():
    return MarketSnapshot(target_key="2330", name="台積電", market="tw", trade_date="2026-12-15",
                          close=1100.0, change_pct=1.5, volume=3.2e7, sma20=1050.0,
                          captured_at=datetime.now(timezone.utc).isoformat())


def test_render_dashboard_escapes_and_links_timecodes():
    ep = _episode()
    ep.status = "done"
    ep.title = "<script>alert(1)</script>"
    m = Mention(episode_id="ep1", target_key="2330", target_name="台積電", relation="direct",
                confidence="inferred", matched_term="台機電", start=65, quote="<b>q</b>")
    html = render_dashboard({"2330": _snap()}, [ep], [m])
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;" in html
    assert "seek('audio-ep1', 65.0)" in html
    assert "AI 推測" in html and "站上 20MA" in html and "直接 1" in html


def _client(tmp_path, monkeypatch, key="secret"):
    from app.controllers.watch_controller import router

    monkeypatch.setattr(settings, "DASHBOARD_KEY", key)
    app = FastAPI()
    app.include_router(router)
    repo = JsonWatchRepository(str(tmp_path / "w.json"))
    asyncio.run(repo.save_snapshot(_snap()))
    app.state.watch_repo = repo
    return TestClient(app)


def test_dashboard_requires_key(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch)
    assert c.get("/dashboard").status_code == 401
    assert c.get("/dashboard?key=wrong").status_code == 401
    r = c.get("/dashboard?key=secret", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/dashboard"
    c.cookies.set("dash_key", "secret")
    r = c.get("/dashboard")
    assert r.status_code == 200 and "台積電" in r.text


def test_dashboard_closed_without_configured_key(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch, key="")
    assert c.get("/dashboard?key=").status_code == 503


def test_poll_cron_parsing():
    from app.watch.schedule import parse_poll_cron

    for spec in settings.PODCAST_POLL_CRONS:
        parse_poll_cron(spec)


def test_no_order_execution_code_in_watch_module():
    """安全界線：看板模組不得出現任何券商或下單相關呼叫。"""
    import pathlib

    src = "".join(p.read_text(encoding="utf-8") for p in pathlib.Path("app/watch").glob("*.py"))
    for word in ("place_order", "submit_order", "broker", "Shioaji", "fugle_trade"):
        assert word not in src


def test_line_link_opens_without_existing_cookie(tmp_path, monkeypatch):
    """LINE 內建瀏覽器沒有 Safari 的 Cookie：推播連結本身就要能登入。"""
    from app.controllers.watch_controller import build_dashboard_link

    c = _client(tmp_path, monkeypatch)
    link = build_dashboard_link("https://svc.example", "ep-abc")
    assert link.startswith("https://svc.example/dashboard?t=") and link.endswith("#ep-abc")
    assert "secret" not in link                     # 推播內容不含密鑰本身
    path = link.replace("https://svc.example", "").split("#")[0]
    r = c.get(path, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/dashboard"
    assert "secret" not in r.headers["set-cookie"]  # Cookie 也不存原始密鑰
    r = c.get("/dashboard")                         # 沿用剛設定的 Cookie
    assert r.status_code == 200 and "台積電" in r.text


def test_expired_or_forged_token_rejected(tmp_path, monkeypatch):
    import time

    from app.controllers.watch_controller import make_access_token

    c = _client(tmp_path, monkeypatch)
    expired = make_access_token(days=7, now=time.time() - 8 * 86400)
    assert c.get(f"/dashboard?t={expired}").status_code == 401
    exp = int(time.time()) + 86400
    assert c.get(f"/dashboard?t={exp}.{'0' * 32}").status_code == 401
    r = c.get("/dashboard?t=garbage")
    assert r.status_code == 401 and "看板需要登入" in r.text


def test_line_message_link_uses_signed_token(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DASHBOARD_KEY", "secret")
    monkeypatch.setattr(settings, "SERVICE_BASE_URL", "https://svc.example")
    line = FakeLine()
    pipe = PodcastPipeline(JsonWatchRepository(str(tmp_path / "w.json")), line_service=line)
    m = Mention(episode_id="ep1", target_key="2330", target_name="台積電", relation="direct",
                confidence="reliable", matched_term="台積電", start=10, quote="q")
    asyncio.run(pipe._notify(_episode(), [m]))
    assert "https://svc.example/dashboard?t=" in line.sent[0] and "#ep-ep1" in line.sent[0]
