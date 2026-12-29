from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Protocol

from src.nirupan_router import Beat, Lang, NirupanCardStore, RouterHit

TOPIC_TO_VERSE_KEY: dict[str, str] = {
    "sharira_tapa": "17.14",
    "vangmaya_tapa": "17.15",
    "manasa_tapa": "17.16",
}


class TTSBackend(Protocol):
    def synthesize(self, text: str, *, lang: Lang) -> bytes: ...


class AudioSink(Protocol):
    def play_wav(self, audio_bytes: bytes) -> None: ...


class CaptionSink(Protocol):
    def emit(self, payload: dict[str, Any]) -> None: ...


@dataclass(frozen=True)
class CaptionFrame:
    card_id: str
    lang: Lang
    beat: Beat
    sub_topic: str | None
    source: str
    lookup_ms: float
    timestamp_range_sec: list[float] | None
    verses: dict[str, str]
    spoken_text: str


def sanitize_for_tts(text: str, lang: Lang) -> str:
    cleaned = " ".join((text or "").split())
    # Remove parenthetical transliterations so TTS doesn't read clunky glosses aloud.
    cleaned = re.sub(r"\s*\([^)]*\)", "", cleaned)
    if lang == "mr":
        # Replace Devanagari sentence delimiters with natural pauses if your TTS stumbles.
        cleaned = cleaned.replace("॥", ".").replace("।", ",")
    return " ".join(cleaned.split())


def build_caption_frame(hit: RouterHit) -> CaptionFrame:
    if hit.sub_topic and hit.sub_topic in TOPIC_TO_VERSE_KEY:
        vk = TOPIC_TO_VERSE_KEY[hit.sub_topic]
        verses = {vk: hit.verses_verbatim[vk]} if vk in hit.verses_verbatim else dict(hit.verses_verbatim)
    else:
        verses = dict(hit.verses_verbatim)

    return CaptionFrame(
        card_id=hit.card_id,
        lang=hit.lang,
        beat=hit.beat,
        sub_topic=hit.sub_topic,
        source=hit.source,
        lookup_ms=hit.lookup_ms,
        timestamp_range_sec=hit.timestamp_range_sec,
        verses=verses,
        spoken_text=hit.spoken_text,
    )


def run_voice_turn(
    store: NirupanCardStore,
    query: str,
    *,
    locked_lang: Lang,
    beat: Beat = "verse_takeaway",
    tts: TTSBackend,
    audio_sink: AudioSink,
    caption_sink: CaptionSink,
    on_metric: Callable[[dict[str, Any]], None] | None = None,
) -> CaptionFrame:
    t0 = time.perf_counter()

    # 1. Deterministic <1 ms retrieval + lang_lock
    hit = store.route(query, beat=beat, locked_lang=locked_lang)

    # 2. UI / caption lane (verbatim Sanskrit + provenance)
    frame = build_caption_frame(hit)
    caption_sink.emit(asdict(frame))

    # 3. TTS / Reachy speech lane
    tts_text = sanitize_for_tts(hit.spoken_text, hit.lang)
    t_tts = time.perf_counter()
    wav_bytes = tts.synthesize(tts_text, lang=hit.lang)
    tts_ms = round((time.perf_counter() - t_tts) * 1000, 2)

    audio_sink.play_wav(wav_bytes)
    total_ms = round((time.perf_counter() - t0) * 1000, 2)

    if on_metric:
        on_metric({
            "card_id": hit.card_id,
            "lang": hit.lang,
            "sub_topic": hit.sub_topic,
            "lookup_ms": hit.lookup_ms,
            "tts_ms": tts_ms,
            "total_ms": total_ms,
        })

    return frame