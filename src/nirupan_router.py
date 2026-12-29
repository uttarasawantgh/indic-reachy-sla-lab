from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Lang = Literal["mr", "en"]
Beat = Literal["verse_takeaway", "core_story", "reflection"]

DEFAULT_CARDS_PATH = Path(__file__).resolve().parents[1] / "data/nirupan_cards.json"

TOPIC_ALIASES: dict[str, tuple[str, ...]] = {
    "sharira_tapa": (
        "sharira", "body", "physical", "17.14", "gopichand", "arunima", "namdev",
        "शरीर", "शारीरिक", "अहिंसा", "पूजन",
    ),
    "vangmaya_tapa": (
        "vangmaya", "speech", "verbal", "voice", "17.15", "svadhyaya", "swadhyaya",
        "वाणी", "वाचिक", "वाङ्मय", "स्वाध्याय",
    ),
    "manasa_tapa": (
        "manasa", "mind", "mental", "mauna", "moun", "17.16", "serenity", "kabir", "ramdas",
        "मन", "मानसिक", "मौन", "सौम्यत्व", "कबीर", "रामदास",
    ),
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


@dataclass(frozen=True)
class RouterHit:
    card_id: str
    lang: Lang
    beat: Beat
    sub_topic: str | None
    spoken_text: str
    verses_verbatim: dict[str, str]
    timestamp_range_sec: list[float] | None
    source: Literal["voice_beats", "sub_topic_voice_summary", "lang_lock_fallback"]
    lookup_ms: float


class NirupanCardStore:
    def __init__(self, cards_path: Path = DEFAULT_CARDS_PATH) -> None:
        doc = json.loads(Path(cards_path).read_text(encoding="utf-8"))
        self._cards_by_id: dict[str, dict] = {}
        for card in doc.get("cards", []):
            cid = card.get("id")
            if cid:
                self._cards_by_id[cid] = card
        if not self._cards_by_id:
            raise ValueError(f"No cards found in {cards_path}")
        self._default_card_id = next(iter(self._cards_by_id))

    @staticmethod
    def resolve_lang(user_text: str, locked_lang: Lang | None = None) -> Lang:
        # Honor explicit lang_lock first; only infer from script if unlocked.
        if locked_lang in ("mr", "en"):
            return locked_lang
        return "mr" if _DEVANAGARI_RE.search(user_text or "") else "en"

    @staticmethod
    def match_sub_topic(query: str) -> str | None:
        q = (query or "").lower()
        for topic_key, keywords in TOPIC_ALIASES.items():
            if any(kw in q for kw in keywords):
                return topic_key
        return None

    def list_sub_topics(self, card_id: str | None = None) -> list[dict[str, object]]:
        card = self._cards_by_id.get(card_id or self._default_card_id) or self._cards_by_id[self._default_card_id]
        verse_map = {"sharira_tapa": "17.14", "vangmaya_tapa": "17.15", "manasa_tapa": "17.16"}
        out = []
        for key, topic in (card.get("sub_topics") or {}).items():
            out.append({
                "key": key,
                "verse": topic.get("verse") or verse_map.get(key, ""),
                "timestamp_range_sec": topic.get("timestamp_range_sec"),
            })
        return out


    def route(
        self,
        query: str,
        *,
        card_id: str | None = None,
        beat: Beat = "verse_takeaway",
        locked_lang: Lang | None = None,
    ) -> RouterHit:
        t0 = time.perf_counter()
        card = self._cards_by_id.get(card_id or self._default_card_id) or self._cards_by_id[self._default_card_id]
        lang = self.resolve_lang(query, locked_lang=locked_lang)
        verses = card.get("verses_verbatim", {})

        topic_key = self.match_sub_topic(query)
        sub_topics = card.get("sub_topics", {})
        if topic_key and topic_key in sub_topics:
            topic = sub_topics[topic_key]
            voice_summary = topic.get("voice_summary") or {}
            text = (voice_summary.get(lang) or "").strip()
            if text:
                return RouterHit(
                    card_id=card["id"],
                    lang=lang,
                    beat=beat,
                    sub_topic=topic_key,
                    spoken_text=text,
                    verses_verbatim=verses,
                    timestamp_range_sec=topic.get("timestamp_range_sec"),
                    source="sub_topic_voice_summary",
                    lookup_ms=round((time.perf_counter() - t0) * 1000, 4),
                )

        voice_beats = card.get("voice_beats") or {}
        beat_map = voice_beats.get(beat) or {}
        text = (beat_map.get(lang) or "").strip()
        if text:
            return RouterHit(
                card_id=card["id"],
                lang=lang,
                beat=beat,
                sub_topic=topic_key,
                spoken_text=text,
                verses_verbatim=verses,
                timestamp_range_sec=None,
                source="voice_beats",
                lookup_ms=round((time.perf_counter() - t0) * 1000, 4),
            )

        # Deterministic, language-locked refusal/fallback—never falls back to chatty LLM.
        fallback = (
            "या कार्डमध्ये मराठीत उपलब्ध सारांश आढळला नाही."
            if lang == "mr"
            else "No locked voice summary is available for this request."
        )
        return RouterHit(
            card_id=card["id"],
            lang=lang,
            beat=beat,
            sub_topic=topic_key,
            spoken_text=fallback,
            verses_verbatim=verses,
            timestamp_range_sec=None,
            source="lang_lock_fallback",
            lookup_ms=round((time.perf_counter() - t0) * 1000, 4),
        )

if __name__ == "__main__":
    store = NirupanCardStore()
    for query, beat, lock in [
        ("What is the main takeaway?", "verse_takeaway", "en"),
        ("मौन म्हणजे काय?", "core_story", "mr"),
        ("Tell me about speech discipline", "reflection", "en"),
    ]:
        hit = store.route(query, beat=beat, locked_lang=lock)
        print(hit.lang, hit.source, hit.sub_topic, f"{hit.lookup_ms} ms", "|", hit.spoken_text[:80])