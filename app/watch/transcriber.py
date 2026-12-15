"""免費語音轉文字：faster-whisper（本機 CPU 推論，不呼叫任何付費 API）。

只在 Podcast Cloud Run Job 的映像中安裝（requirements-podcast.txt），
主服務映像不需要，所以這裡延遲匯入。
"""

from __future__ import annotations

import os
import tempfile
from typing import Callable, List, Optional

import httpx

from app.core.config import settings
from app.core.logging import logger
from app.watch.models import TranscriptSegment
from app.watch.watchlist import WHISPER_INITIAL_PROMPT


def download_audio(url: str, timeout: float = 300.0) -> str:
    """下載音檔到暫存檔，回傳路徑。呼叫端負責刪除。"""
    fd, path = tempfile.mkstemp(suffix=".mp3")
    os.close(fd)
    with httpx.stream("GET", url, timeout=timeout, follow_redirects=True) as resp:
        resp.raise_for_status()
        with open(path, "wb") as f:
            for chunk in resp.iter_bytes(1 << 16):
                f.write(chunk)
    return path


def _traditional_converter() -> Callable[[str], str]:
    """Whisper 即使給了繁體提示詞，仍常輸出簡體（例如「台积电」），
    會讓比對漏掉。轉成台灣繁體後再比對；沒裝 OpenCC 時原樣回傳。"""
    try:
        from opencc import OpenCC

        cc = OpenCC("s2twp")
        return cc.convert
    except Exception:  # pragma: no cover - 只在缺套件時發生
        logger.warning("[Whisper] 未安裝 OpenCC，轉錄文字不做簡轉繁")
        return lambda t: t


class WhisperTranscriber:
    def __init__(
        self,
        model_size: Optional[str] = None,
        compute_type: Optional[str] = None,
        cpu_threads: Optional[int] = None,
    ):
        self.model_size = model_size or settings.WHISPER_MODEL_SIZE
        self.compute_type = compute_type or settings.WHISPER_COMPUTE_TYPE
        self.cpu_threads = cpu_threads or settings.WHISPER_CPU_THREADS
        self._model = None

    def _get_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel  # 延遲匯入：只有 Job 映像有裝

            logger.info(f"[Whisper] 載入模型 {self.model_size} ({self.compute_type})")
            self._model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
            )
        return self._model

    def transcribe(
        self,
        audio_path: str,
        on_progress: Optional[Callable[[float], None]] = None,
    ) -> List[TranscriptSegment]:
        model = self._get_model()
        segments_iter, info = model.transcribe(
            audio_path,
            language="zh",
            initial_prompt=WHISPER_INITIAL_PROMPT,
            vad_filter=True,          # 跳過片頭音樂與靜音，省時間也減少幻聽
            beam_size=1,              # CPU 上 beam=1 快很多，準確度差距小
            condition_on_previous_text=False,  # 避免一段出錯後連續重複
        )
        to_trad = _traditional_converter()
        out: List[TranscriptSegment] = []
        for s in segments_iter:
            out.append(TranscriptSegment(
                start=float(s.start),
                end=float(s.end),
                text=to_trad(s.text.strip()),
                avg_logprob=float(s.avg_logprob),
                no_speech_prob=float(s.no_speech_prob),
            ))
            if on_progress and info.duration:
                on_progress(min(1.0, s.end / info.duration))
        logger.info(f"[Whisper] 完成：{len(out)} 段，音檔 {info.duration:.0f} 秒")
        return out
