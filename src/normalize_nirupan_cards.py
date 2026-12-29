import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRANSCRIPT_PATH = REPO_ROOT / "data/transcripts/gita_17_14_16_batch/AUD-20261217-WA0007.mp3.json"
CARDS_PATH = REPO_ROOT / "data/nirupan_cards.json"


def first_sentence(text: str, max_len: int = 220) -> str:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return ""
    parts = re.split(r"(?<=[.!?।॥])\s+", cleaned)
    lead = parts[0] if parts else cleaned
    return lead if len(lead) <= max_len else lead[: max_len - 1].rsplit(" ", 1)[0] + "…"


def parse_range(val, indices, entries) -> list[float]:
    if indices and entries:
        valid = [entries[i] for i in indices if 0 <= i < len(entries)]
        if valid:
            return [
                round(float(valid[0]["start_time_seconds"]), 1),
                round(float(valid[-1]["end_time_seconds"]), 1),
            ]
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return [float(val[0]), float(val[1])]
    if isinstance(val, str) and "-" in val:
        a, b = val.split("-", 1)
        return [float(a.strip()), float(b.strip())]
    return [float(val), float(val)]


def main() -> None:
    raw = json.loads(TRANSCRIPT_PATH.read_text(encoding="utf-8"))
    entries = (raw.get("diarized_transcript") or {}).get("entries") or []

    doc = json.loads(CARDS_PATH.read_text(encoding="utf-8"))
    for card in doc.get("cards", []):
        sub_topics = card.get("sub_topics", {})
        for key, topic in sub_topics.items():
            topic["timestamp_range_sec"] = parse_range(
                topic.get("timestamp_sec"),
                topic.get("entry_indices"),
                entries,
            )
            topic["voice_summary"] = {
                "mr": first_sentence(topic.get("summary_mr", "")),
                "en": first_sentence(topic.get("summary_en", "")),
            }

        beats = card.get("beats", {})
        card["voice_beats"] = {
            "verse_takeaway": {
                "mr": first_sentence(beats.get("verse_takeaway", {}).get("mr", "")),
                "en": first_sentence(beats.get("verse_takeaway", {}).get("en", "")),
            },
            "core_story": {
                "mr": first_sentence(beats.get("core_story", {}).get("mr", "")),
                "en": first_sentence(beats.get("core_story", {}).get("en", "")),
            },
            "reflection": {
                "mr": first_sentence(beats.get("reflection", {}).get("mr", "")),
                "en": first_sentence(beats.get("reflection", {}).get("en", "")),
            },
        }

    CARDS_PATH.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Normalized {CARDS_PATH}")


if __name__ == "__main__":
    main()