from __future__ import annotations

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from sarvamai import SarvamAI

REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / ".env")

TRANSCRIPT_PATH = REPO_ROOT / "data/transcripts/gita_17_14_16_batch/AUD-20261217-WA0007.mp3.json"
CACHE_DIR = REPO_ROOT / "data/transcripts/gita_17_14_16_batch/llm_slices"
OUT_PATH = REPO_ROOT / "data/nirupan_cards.json"

CANONICAL_VERSES = {
    "17.14": "देवद्विजगुरुप्राज्ञपूजनं शौचमार्जवम् । ब्रह्मचर्यमहिंसा च शारीरं तप उच्यते ॥",
    "17.15": "अनुद्वेगकरं वाक्यं सत्यं प्रियहितं च यत् । स्वाध्यायाभ्यसनं चैव वाङ्मयं तप उच्यते ॥",
    "17.16": "मनःप्रसादः सौम्यत्वं मौनमात्मविनिग्रहः । भावसंशुद्धिरित्येतत्तपो मानसमुच्यते ॥",
}

SLICES = [
    ("sharira_tapa", "17.14", 0.0, 637.5),
    ("vangmaya_tapa", "17.15", 637.5, 779.5),
    ("manasa_tapa", "17.16", 779.5, 99999.0),
]


def extract_json_text(resp) -> str:
    choice = resp.choices[0]
    msg = choice.message
    content = getattr(msg, "content", None)
    if isinstance(content, str) and content.strip():
        text = content.strip()
        return re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
    reasoning = getattr(msg, "reasoning_content", None)
    raise RuntimeError(
        f"Empty message.content (finish_reason={getattr(choice, 'finish_reason', None)}, "
        f"has_reasoning={bool(reasoning)})"
    )


def slice_entries(entries: list[dict], start_s: float, end_s: float) -> list[dict]:
    out = []
    for idx, e in enumerate(entries):
        t0 = float(e.get("start_time_seconds", 0.0))
        if start_s <= t0 < end_s:
            out.append({
                "i": idx,
                "t": [round(t0, 1), round(float(e.get("end_time_seconds", t0)), 1)],
                "text": e["transcript"].strip(),
            })
    return out


def distill_slice(
    client: SarvamAI,
    key: str,
    verse: str,
    entries_slice: list[dict],
    request_id: str,
) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{key}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    system_prompt = (
        "Distill ONE Marathi Bhagavad Gita nirupan slice into strict JSON (no markdown fences). "
        "Ground every claim, name, and analogy ONLY in the provided entries; do not invent quotes "
        "or fabricate stories. If a slice contains no distinct narrative anecdote, set story_mr and "
        "story_en to empty strings \"\". "
        "Return keys: sub_topic_key, verse, timestamp_sec, entry_indices, "
        "summary_mr, summary_en, story_mr, story_en, "
        "key_examples (list of short strings), reflection_mr, reflection_en."
    )
    user_payload = json.dumps(
        {"request_id": request_id, "sub_topic_key": key, "verse": verse, "entries": entries_slice},
        ensure_ascii=False,
    )

    kwargs = dict(
        model="sarvam-105b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload},
        ],
        temperature=0.2,
        max_tokens=16384,
    )
    try:
        resp = client.chat.completions(reasoning_effort="low", **kwargs)
    except TypeError:
        resp = client.chat.completions(**kwargs)

    text = extract_json_text(resp)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"[{key}] JSON parse failed: {exc}\nSnippet: {text[:500]}") from exc

    cache_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def _build_sub_topic_beats(part: dict) -> dict[str, dict[str, str]]:
    """Map model-distilled fields directly into per-sub-topic beats without fabricating text."""
    return {
        "verse_takeaway": {
            "mr": (part.get("summary_mr") or "").strip(),
            "en": (part.get("summary_en") or "").strip(),
        },
        "core_story": {
            "mr": (part.get("story_mr") or "").strip(),
            "en": (part.get("story_en") or "").strip(),
        },
        "reflection": {
            "mr": (part.get("reflection_mr") or "").strip(),
            "en": (part.get("reflection_en") or "").strip(),
        },
    }


def main() -> None:
    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key:
        raise RuntimeError("SARVAM_API_KEY is not set")

    raw = json.loads(TRANSCRIPT_PATH.read_text(encoding="utf-8"))
    entries = (raw.get("diarized_transcript") or {}).get("entries") or []
    request_id = raw.get("request_id", "")
    client = SarvamAI(api_subscription_key=api_key)

    parts: dict[str, dict] = {}
    sub_topic_beats: dict[str, dict[str, dict[str, str]]] = {}

    for key, verse, t_start, t_end in SLICES:
        seg = slice_entries(entries, t_start, t_end)
        print(f"Distilling {key} ({len(seg)} entries)...")
        part = distill_slice(client, key, verse, seg, request_id)
        part.setdefault("sub_topic_key", key)
        part.setdefault("verse", verse)
        part.setdefault("story_mr", "")
        part.setdefault("story_en", "")
        parts[key] = part
        sub_topic_beats[key] = _build_sub_topic_beats(part)

    sharira = parts["sharira_tapa"]
    vangmaya = parts["vangmaya_tapa"]
    manasa = parts["manasa_tapa"]

    card = {
        "id": "gita_17_14_16_nirupan",
        "work": "bhagavad_gita",
        "chapter": 17,
        "verses": [14, 15, 16],
        "source_audio": "AUD-20261217-WA0007.mp3",
        "source_lang": "mr-IN",
        "verses_verbatim": CANONICAL_VERSES,
        "beats": {
            "verse_takeaway": {
                "mr": f"{sharira.get('summary_mr', '')} {vangmaya.get('summary_mr', '')}".strip(),
                "en": f"{sharira.get('summary_en', '')} {vangmaya.get('summary_en', '')}".strip(),
            },
            "core_story": {
                "mr": (manasa.get("story_mr") or manasa.get("summary_mr") or "").strip(),
                "en": (manasa.get("story_en") or manasa.get("summary_en") or "").strip(),
            },
            "reflection": {
                "mr": (
                    manasa.get("reflection_mr")
                    or vangmaya.get("reflection_mr")
                    or sharira.get("reflection_mr")
                    or ""
                ).strip(),
                "en": (
                    manasa.get("reflection_en")
                    or vangmaya.get("reflection_en")
                    or sharira.get("reflection_en")
                    or ""
                ).strip(),
            },
        },
        "sub_topic_beats": sub_topic_beats,
        "sub_topics": parts,
        "provenance": {
            "source_request_id": request_id,
            "model": "sarvam-105b",
            "entry_count": len(entries),
            "canonical_verses_locked": True,
            "cached_slices_dir": str(CACHE_DIR.relative_to(REPO_ROOT)),
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"cards": [card]}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()