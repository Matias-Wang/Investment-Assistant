"""逐段比對轉錄文字與追蹤標的，產生命中紀錄。

刻意不經 AI：同一份轉錄每次比對結果都相同，可重現、可測試。
AI 只在後段用來整理摘要（見 `podcast_pipeline`），不決定是否命中。
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Sequence, Tuple

from app.watch.models import Mention, TranscriptSegment
from app.watch.watchlist import WATCH_TARGETS, WatchTarget

# Whisper 該段平均 log 機率低於此值，視為轉寫不夠可靠
DEFAULT_MIN_LOGPROB = -0.6
# 該段「其實沒人講話」的機率高於此值，同樣不可靠
DEFAULT_MAX_NO_SPEECH = 0.5
# 同一標的在此秒數內的連續命中合併為一筆，避免一段討論刷出十幾筆
MERGE_WINDOW_SECONDS = 45.0


def _compile(term: str) -> re.Pattern:
    """英數字詞加上邊界，避免「GG」誤中「EGG」、「2330」誤中「23300」。
    中文詞直接比對子字串。比對一律不分大小寫。"""
    escaped = re.escape(term).replace(r"\ ", r"\s*")
    if re.fullmatch(r"[A-Za-z0-9 .\-]+", term):
        return re.compile(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", re.IGNORECASE)
    return re.compile(escaped, re.IGNORECASE)


class _Rule:
    def __init__(self, target: WatchTarget, term: str, relation: str, via_homophone: bool):
        self.target = target
        self.term = term
        self.relation = relation
        self.via_homophone = via_homophone
        self.pattern = _compile(term)


def _build_rules(targets: Sequence[WatchTarget]) -> List[_Rule]:
    rules: List[_Rule] = []
    for t in targets:
        # 長詞優先，讓「台積電」先於「台積」命中，matched_term 較精確
        for term in sorted(t.aliases, key=len, reverse=True):
            rules.append(_Rule(t, term, "direct", False))
        for term in sorted(t.homophones, key=len, reverse=True):
            rules.append(_Rule(t, term, "direct", True))
        for term in sorted(t.indirect, key=len, reverse=True):
            rules.append(_Rule(t, term, "indirect", False))
    return rules


def _context(segments: Sequence[TranscriptSegment], i: int) -> str:
    """原句加上前後各一段，讓人不用聽就大致知道在講什麼。"""
    parts = [s.text.strip() for s in segments[max(0, i - 1): i + 2]]
    return " ".join(p for p in parts if p)


def _segment_is_clear(seg: TranscriptSegment, min_logprob: float, max_no_speech: float) -> bool:
    if seg.avg_logprob is not None and seg.avg_logprob < min_logprob:
        return False
    if seg.no_speech_prob is not None and seg.no_speech_prob > max_no_speech:
        return False
    return True


def match_segments(
    episode_id: str,
    segments: Sequence[TranscriptSegment],
    targets: Optional[Iterable[WatchTarget]] = None,
    min_logprob: float = DEFAULT_MIN_LOGPROB,
    max_no_speech: float = DEFAULT_MAX_NO_SPEECH,
) -> List[Mention]:
    rules = _build_rules(list(targets) if targets is not None else WATCH_TARGETS)
    raw: List[Mention] = []

    for i, seg in enumerate(segments):
        text = seg.text or ""
        # 同一段、同一標的、同一關聯只記一次（取第一條命中的規則）
        seen: set[Tuple[str, str]] = set()
        clear = _segment_is_clear(seg, min_logprob, max_no_speech)
        for rule in rules:
            k = (rule.target.key, rule.relation)
            if k in seen:
                continue
            # 已有直接命中時，同段的間接命中沒有資訊量
            if rule.relation == "indirect" and (rule.target.key, "direct") in seen:
                continue
            if not rule.pattern.search(text):
                continue
            seen.add(k)

            if rule.via_homophone:
                confidence = "inferred"
                reason = f"轉錄寫成「{rule.term}」，依發音推測為{rule.target.name}"
            elif not clear:
                confidence = "inferred"
                reason = "這段語音辨識信心偏低，文字可能有誤"
            else:
                confidence = "reliable"
                reason = "轉錄逐字對到名稱，且辨識信心達門檻"

            raw.append(Mention(
                episode_id=episode_id,
                target_key=rule.target.key,
                target_name=rule.target.name,
                relation=rule.relation,
                confidence=confidence,
                matched_term=rule.term,
                start=round(seg.start, 1),
                quote=_context(segments, i),
                reason=reason,
            ))

    return _merge_nearby(raw)


def _merge_nearby(mentions: List[Mention]) -> List[Mention]:
    """同標的、同關聯、相隔不到 MERGE_WINDOW_SECONDS 的命中合併。
    合併後保留最早的時間碼；只要其中一筆可靠，整筆就算可靠。"""
    mentions = sorted(mentions, key=lambda m: (m.target_key, m.relation, m.start))
    merged: List[Mention] = []
    for m in mentions:
        last = merged[-1] if merged else None
        if (
            last
            and last.target_key == m.target_key
            and last.relation == m.relation
            and m.start - last.start <= MERGE_WINDOW_SECONDS
        ):
            if last.confidence == "inferred" and m.confidence == "reliable":
                # 升級為可靠，但時間碼仍用最早那筆，方便從頭聽
                merged[-1] = last.model_copy(update={
                    "confidence": "reliable",
                    "matched_term": m.matched_term,
                    "reason": m.reason,
                })
            continue
        merged.append(m)
    return sorted(merged, key=lambda m: m.start)
