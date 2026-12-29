from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import gradio as gr
from dotenv import load_dotenv
from sarvamai import SarvamAI

from src.nirupan_router import Beat, Lang, NirupanCardStore
from src.reachy_live_turn import ReachyAudioSink, SarvamReachyTTS

REPO_ROOT = Path(__file__).resolve().parent
load_dotenv(REPO_ROOT / ".env")

CARDS_PATH = Path(os.environ.get("NIRUPAN_CARDS_PATH", str(REPO_ROOT / "data/nirupan_cards.json")))

from PIL import Image
COVER_IMAGE_PATH = REPO_ROOT / "tapas_vani_cover.jpeg"

# SLA thresholds (ms) configurable via .env
SLA_LOOKUP_TARGET_MS = float(os.environ.get("SLA_LOOKUP_TARGET_MS", "1.0"))
SLA_LLM_TARGET_MS = float(os.environ.get("SLA_LLM_TARGET_MS", "8000.0"))
SLA_TTS_TARGET_MS = float(os.environ.get("SLA_TTS_TARGET_MS", "5000.0"))
SLA_TOTAL_TARGET_MS = float(os.environ.get("SLA_TOTAL_TARGET_MS", "15000.0"))
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "2048"))

# Initialize once at startup so every turn keeps sub-millisecond routing.
STORE = NirupanCardStore()
TTS = SarvamReachyTTS()

SARVAM_API_KEY = os.environ.get("SARVAM_API_KEY", "")
SARVAM_CHAT_MODEL = os.environ.get("SARVAM_CHAT_MODEL", "sarvam-105b")
SARVAM_CLIENT = SarvamAI(api_subscription_key=SARVAM_API_KEY) if SARVAM_API_KEY else None

SUB_TOPIC_CHOICES = ["sharira_tapa", "vangmaya_tapa", "manasa_tapa"]
BEAT_CHOICES: list[Beat] = ["verse_takeaway", "core_story", "reflection"]
SUMMARY_OPTION = "Slice Summary (sub_topic_beats — no LLM)"

SUB_TOPIC_VERSE: dict[str, str] = {
    "sharira_tapa": "17.14",
    "vangmaya_tapa": "17.15",
    "manasa_tapa": "17.16",
}

SUB_TOPIC_WINDOW: dict[str, list[float]] = {
    "sharira_tapa": [0.0, 637.5],
    "vangmaya_tapa": [637.5, 779.5],
    "manasa_tapa": [779.5, 1428.0],
}

CURATED_PRESET_QUESTIONS: dict[str, dict[str, list[str]]] = {
    "sharira_tapa": {
        "mr": [
            "गीता १७.१४ मधील शारीरिक तपाची पाच लक्षणे कोणती आहेत?",
            "अहिंसा आणि ब्रह्मचर्य यांचा शारीर तपाशी काय संबंध आहे?",
            "शौच आणि आर्जव म्हणजे काय?",
            "शारीरिक तप आणि दैनंदिन आचरण यांचा समतोल कसा साधावा?",
        ],
        "en": [
            "What are the five marks of physical austerity (sharira tapa) in Gita 17.14?",
            "How do non-harm and restraint shape sharira tapa?",
            "Why are purity and uprightness part of physical discipline?",
            "How can sharira tapa be practiced sustainably in daily life?",
        ],
    },
    "vangmaya_tapa": {
        "mr": [
            "गीता १७.१५ नुसार वाङ्मय तप म्हणजे काय?",
            "स्वाध्यायाभ्यासन का महत्त्वाचे आहे?",
            "अनुद्वेगकर, सत्य आणि प्रिय भाषण कसे ओळखावे?",
            "संवादात कटुता टाळून संयम कसा ठेवावा?",
        ],
        "en": [
            "What defines austerity of speech (vangmaya tapa) in Gita 17.15?",
            "Why is regular study (svadhyaya) included in speech penance?",
            "How do you balance truthfulness with kindness in conversation?",
            "What distinguishes constructive speech from harshness?",
        ],
    },
    "manasa_tapa": {
        "mr": [
            "मौन म्हणजे केवळ न बोलणे का नाही?",
            "मनःप्रसाद आणि सौम्यत्व यांचा अर्थ काय?",
            "भावसंशुद्धी मानसिक तपाशी कशी जोडलेली आहे?",
            "आत्मविनिग्रह कशामुळे साधतो?",
        ],
        "en": [
            "Why is mental silence (mauna) more than not speaking?",
            "What do serenity (manah-prasad) and gentleness mean in Gita 17.16?",
            "How does purity of intent anchor mental austerity?",
            "How does inner restraint steady reactions under stress?",
        ],
    },
}


def _load_primary_card(path: Path = CARDS_PATH) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        cards = raw.get("cards") or []
        if cards and isinstance(cards[0], dict):
            return cards[0]
        if "sub_topic_beats" in raw or "sub_topics" in raw:
            return raw
    return {}


CARD_DATA = _load_primary_card()


def _extract_card_questions(card: dict[str, Any]) -> dict[str, dict[str, list[str]]]:
    """Extract any explicit questions stored in nirupan_cards.json per slice/lang."""
    extracted: dict[str, dict[str, list[str]]] = {
        s: {"mr": [], "en": []} for s in SUB_TOPIC_CHOICES
    }
    sub_topics = card.get("sub_topics") or {}
    for s in SUB_TOPIC_CHOICES:
        obj = sub_topics.get(s) or {}
        for lang in ("mr", "en"):
            q_list = obj.get(f"questions_{lang}") or obj.get("questions") or []
            if isinstance(q_list, list):
                for q in q_list:
                    if isinstance(q, str) and q.strip():
                        extracted[s][lang].append(q.strip())
    return extracted


def build_preset_catalog(card: dict[str, Any]) -> dict[str, dict[str, list[str]]]:
    card_qs = _extract_card_questions(card)
    catalog: dict[str, dict[str, list[str]]] = {}
    for s in SUB_TOPIC_CHOICES:
        catalog[s] = {}
        for lang in ("mr", "en"):
            merged: list[str] = []
            for q in card_qs[s][lang] + CURATED_PRESET_QUESTIONS[s][lang]:
                if q not in merged:
                    merged.append(q)
            catalog[s][lang] = merged[:5]
    return catalog


PRESET_CATALOG = build_preset_catalog(CARD_DATA)
ALLOWED_QUESTIONS: set[str] = {
    q
    for by_lang in PRESET_CATALOG.values()
    for qs in by_lang.values()
    for q in qs
}


def preset_choices(sub_topic: str, lang: Lang) -> list[str]:
    lang_key: Lang = "en" if lang == "en" else "mr"
    items = PRESET_CATALOG.get(sub_topic, {}).get(lang_key, [])
    return [SUMMARY_OPTION, *items]


def resolve_selected_question(selected_question: str | None) -> tuple[str, str]:
    """Returns ('summary', '') or ('qa', validated_question)."""
    q = (selected_question or "").strip()
    if not q or q == SUMMARY_OPTION:
        return "summary", ""
    if q not in ALLOWED_QUESTIONS:
        raise ValueError("Selected question is not in the validated preset catalog.")
    return "qa", q


def resolve_sub_topic_beat_text(
    card: dict[str, Any],
    sub_topic: str,
    beat: Beat,
    lang: Lang,
) -> tuple[str, str]:
    stb = card.get("sub_topic_beats") or {}
    sub_beats = stb.get(sub_topic) or {}
    beat_entry = sub_beats.get(beat) or {}
    text = (beat_entry.get(lang) or "").strip()
    if text:
        return text, f"sub_topic_beats.{sub_topic}.{beat}.{lang}"

    sub_topics = card.get("sub_topics") or {}
    sub_obj = sub_topics.get(sub_topic) or {}
    if beat == "verse_takeaway":
        text = (sub_obj.get(f"summary_{lang}") or "").strip()
    elif beat == "core_story":
        text = (sub_obj.get(f"story_{lang}") or "").strip()
    elif beat == "reflection":
        text = (sub_obj.get(f"reflection_{lang}") or "").strip()
    if text:
        return text, f"sub_topics.{sub_topic}.{beat}.{lang}"

    card_beats = card.get("beats") or {}
    text = ((card_beats.get(beat) or {}).get(lang) or "").strip()
    if text:
        return text, f"beats.{beat}.{lang}"

    return "", "none"


def _verses_for_sub_topic(card: dict[str, Any], sub_topic: str) -> dict[str, str]:
    all_verses = card.get("verses_verbatim") or {}
    verse_num = SUB_TOPIC_VERSE.get(sub_topic)
    if verse_num and verse_num in all_verses:
        return {verse_num: all_verses[verse_num]}
    return all_verses


def _window_for_sub_topic(card: dict[str, Any], sub_topic: str) -> list[float]:
    sub_obj = ((card.get("sub_topics") or {}).get(sub_topic)) or {}
    ts = sub_obj.get("timestamp_sec")
    if isinstance(ts, list) and len(ts) == 2:
        return [float(ts[0]), float(ts[1])]
    if isinstance(ts, (int, float)):
        default_win = SUB_TOPIC_WINDOW.get(sub_topic, [float(ts), float(ts)])
        return [float(ts), default_win[1]]
    return SUB_TOPIC_WINDOW.get(sub_topic, [0.0, 0.0])


class GradioCaptionSink:
    def __init__(self) -> None:
        self.payload: dict[str, Any] | None = None

    def emit(self, payload: dict[str, Any]) -> None:
        self.payload = payload


def _build_grounding_context(card: dict[str, Any], hit: Any) -> str:
    sub_topic = getattr(hit, "sub_topic", None) or "manasa_tapa"
    lang: Lang = getattr(hit, "lang", None) or "en"
    parts: list[str] = []

    verses = getattr(hit, "verses_verbatim", None) or _verses_for_sub_topic(card, sub_topic)
    if verses:
        parts.append("Verses:")
        for ref, text in verses.items():
            parts.append(f"- {ref}: {text}")

    stb = ((card.get("sub_topic_beats") or {}).get(sub_topic)) or {}
    for b_key in BEAT_CHOICES:
        b_txt = ((stb.get(b_key) or {}).get(lang) or "").strip()
        if b_txt:
            parts.append(f"{b_key} ({lang}): {b_txt}")

    spoken = getattr(hit, "spoken_text", None)
    if spoken:
        parts.append(f"Routed Discourse:\n{spoken}")

    return "\n".join(parts).strip()


def answer_with_grounding(query: str, context: str, *, lang: Lang) -> str:
    if SARVAM_CLIENT is None:
        raise RuntimeError("SARVAM_API_KEY is not set")

    lang_rule = (
        "Respond strictly in natural, spoken Marathi (Devanagari script only)."
        if lang == "mr"
        else "Respond strictly in natural, spoken English."
    )
    system_msg = (
        "You are a concise voice assistant explaining Bhagavad Gita 17.14-16 Nirupan. "
        f"{lang_rule} "
        "Answer ONLY from the provided context in 2-3 short sentences for TTS. "
        "No markdown, bullets, or emojis."
    )

    def _call(ctx: str, max_toks: int) -> str:
        resp = SARVAM_CLIENT.chat.completions(
            model=SARVAM_CHAT_MODEL,
            temperature=0.2,
            max_tokens=max_toks,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {query}"},
            ],
        )
        choice = resp.choices[0]
        content = getattr(choice.message, "content", None)
        if isinstance(content, str) and content.strip():
            return re.sub(r"^```(?:json|text)?\s*|\s*```$", "", content.strip(), flags=re.S).strip()
        raise RuntimeError(f"Empty content (finish_reason={getattr(choice, 'finish_reason', None)})")

    try:
        return _call(context[:1800], max(LLM_MAX_TOKENS if "LLM_MAX_TOKENS" in globals() else 2048, 2048))
    except RuntimeError:
        return _call(context[:800], 2048)


def _format_sla_footer(history: list[dict[str, Any]], latest: dict[str, Any]) -> str:
    lookup_ms = float(latest.get("lookup_ms") or 0.0)
    llm_ms = float(latest.get("llm_ms") or 0.0)
    tts_ms = float(latest.get("tts_ms") or 0.0)
    total_ms = float(latest.get("total_ms") or 0.0)
    used_llm = bool(latest.get("used_llm"))
    has_error = bool(latest.get("has_error"))

    lookup_ok = lookup_ms <= SLA_LOOKUP_TARGET_MS
    llm_ok = (not used_llm) or (llm_ms <= SLA_LLM_TARGET_MS)
    tts_ok = tts_ms <= SLA_TTS_TARGET_MS
    total_ok = total_ms <= SLA_TOTAL_TARGET_MS
    turn_pass = (not has_error) and lookup_ok and llm_ok and tts_ok and total_ok

    n = len(history)
    avg_lookup = sum(r["lookup_ms"] for r in history) / n
    avg_llm = sum(r["llm_ms"] for r in history) / n
    avg_tts = sum(r["tts_ms"] for r in history) / n
    avg_total = sum(r["total_ms"] for r in history) / n
    pass_count = sum(1 for r in history if r["sla_pass"])
    pass_rate = (pass_count / n) * 100.0

    badge = "PASS" if turn_pass else "BREACH"
    llm_status = (
        "BYPASSED"
        if not used_llm
        else ("ERROR" if latest.get("llm_error") else ("PASS" if llm_ok else "BREACH"))
    )
    tts_status = "ERROR" if latest.get("tts_error") else ("PASS" if tts_ok else "BREACH")

    return (
        f"### SLA Telemetry — Latest Turn: **{badge}** (Session Pass Rate: **{pass_rate:.1f}%**, {pass_count}/{n})\n\n"
        "| Stage | Latest (ms) | Session Avg (ms) | SLA Target (ms) | Status |\n"
        "| :--- | ---: | ---: | ---: | :---: |\n"
        f"| Routing Lookup | {lookup_ms:.4f} | {avg_lookup:.4f} | <= {SLA_LOOKUP_TARGET_MS:.1f} | {'PASS' if lookup_ok else 'BREACH'} |\n"
        f"| Grounded LLM (`{SARVAM_CHAT_MODEL}`) | {llm_ms:.2f} | {avg_llm:.2f} | <= {SLA_LLM_TARGET_MS:.1f} | {llm_status} |\n"
        f"| Sarvam TTS (`{TTS.model}`) | {tts_ms:.2f} | {avg_tts:.2f} | <= {SLA_TTS_TARGET_MS:.1f} | {tts_status} |\n"
        f"| End-to-End Turn | {total_ms:.2f} | {avg_total:.2f} | <= {SLA_TOTAL_TARGET_MS:.1f} | {'PASS' if total_ok else 'BREACH'} |"
    )


def handle_turn(
    selected_question: str,
    lang: Lang,
    beat: Beat,
    sub_topic: str,
    sla_history: list[dict[str, Any]] | None,
) -> tuple[str | None, str, str, str, str, list[dict[str, Any]]]:
    history = list(sla_history or [])
    out_wav = Path(f"/tmp/tapas_vani_gradio_{lang}_{int(time.time() * 1000)}.wav")
    audio_sink = ReachyAudioSink(save_wav_path=out_wav)
    caption_sink = GradioCaptionSink()
    used_llm = False
    llm_err = ""
    tts_err = ""
    wav_path_out: str | None = None

    mode, clean_query = resolve_selected_question(selected_question)

    if mode == "summary":
        t0 = time.perf_counter()
        spoken_text, beat_source = resolve_sub_topic_beat_text(CARD_DATA, sub_topic, beat, lang)
        lookup_ms = (time.perf_counter() - t0) * 1000.0

        tts_ms = 0.0
        if spoken_text:
            t_tts = time.perf_counter()
            try:
                wav_bytes = TTS.synthesize(spoken_text, lang=lang)
                audio_sink.play_wav(wav_bytes)
                wav_path_out = str(out_wav)
            except Exception as exc:
                tts_err = f"{type(exc).__name__}: {exc}"
            tts_ms = (time.perf_counter() - t_tts) * 1000.0
            answer_text = spoken_text
            mode_label = f"Summary ({beat_source})"
        else:
            answer_text = f"_No `{beat}` content in `{sub_topic}` ({lang}) for this transcript slice._"
            mode_label = f"Summary (empty {beat})"

        llm_ms = 0.0
        llm_ms_str = "0.0 ms (bypassed)"
        cap = {
            "lang": lang,
            "sub_topic": sub_topic,
            "verses": _verses_for_sub_topic(CARD_DATA, sub_topic),
            "timestamp_range_sec": _window_for_sub_topic(CARD_DATA, sub_topic),
        }
        caption_sink.emit(cap)
        total_val = lookup_ms + tts_ms

    else:
        used_llm = True
        t0 = time.perf_counter()
        hit = STORE.route(clean_query, locked_lang=lang, beat=beat)
        lookup_ms = (time.perf_counter() - t0) * 1000.0

        context = _build_grounding_context(CARD_DATA, hit)
        t_llm = time.perf_counter()
        try:
            answer_text = answer_with_grounding(clean_query, context, lang=hit.lang)
        except Exception as exc:
            llm_err = f"{type(exc).__name__}: {exc}"
            answer_text = f"Grounded Q&A failed ({llm_err}). Check SARVAM_API_KEY and {SARVAM_CHAT_MODEL}."
        llm_ms = (time.perf_counter() - t_llm) * 1000.0

        tts_ms = 0.0
        if not llm_err and answer_text.strip():
            t_tts = time.perf_counter()
            try:
                wav_bytes = TTS.synthesize(answer_text, lang=hit.lang)
                audio_sink.play_wav(wav_bytes)
                wav_path_out = str(out_wav)
            except Exception as exc:
                tts_err = f"{type(exc).__name__}: {exc}"
            tts_ms = (time.perf_counter() - t_tts) * 1000.0

        cap = {
            "lang": hit.lang,
            "sub_topic": hit.sub_topic,
            "verses": hit.verses_verbatim or _verses_for_sub_topic(CARD_DATA, hit.sub_topic),
            "timestamp_range_sec": hit.timestamp_range_sec or _window_for_sub_topic(CARD_DATA, hit.sub_topic),
        }
        caption_sink.emit(cap)
        llm_ms_str = f"{llm_ms:.2f} ms"
        mode_label = f"Grounded Q&A ({SARVAM_CHAT_MODEL})"
        total_val = lookup_ms + llm_ms + tts_ms

    has_error = bool(llm_err or tts_err)
    sla_pass = (
        (not has_error)
        and lookup_ms <= SLA_LOOKUP_TARGET_MS
        and ((not used_llm) or llm_ms <= SLA_LLM_TARGET_MS)
        and tts_ms <= SLA_TTS_TARGET_MS
        and total_val <= SLA_TOTAL_TARGET_MS
    )

    latest_record = {
        "lookup_ms": lookup_ms,
        "llm_ms": llm_ms,
        "tts_ms": tts_ms,
        "total_ms": total_val,
        "used_llm": used_llm,
        "llm_error": llm_err,
        "tts_error": tts_err,
        "has_error": has_error,
        "sla_pass": sla_pass,
    }
    history.append(latest_record)
    sla_footer_md = _format_sla_footer(history, latest_record)

    verses = cap.get("verses") or {}
    verses_md = (
        "\n\n".join(f"**Verse {k}**\n> {v}" for k, v in verses.items())
        if verses
        else "_No verbatim verse citation returned for this turn._"
    )

    ts_range = cap.get("timestamp_range_sec") or []
    ts_str = f"{ts_range[0]}s – {ts_range[1]}s" if len(ts_range) == 2 else "n/a"

    error_prefix = ""
    if llm_err:
        error_prefix = f"**LLM Error:** `{llm_err}`\n\n"
    elif tts_err:
        error_prefix = f"**TTS Error:** `{tts_err}`\n\n"

    metrics_md = (
        f"**Mode:** `{mode_label}`  |  "
        f"**Beat:** `{beat}`  |  "
        f"**Language Lock:** `{cap.get('lang', lang)}`  |  "
        f"**Sub-topic:** `{cap.get('sub_topic', sub_topic)}`  |  "
        f"**Source Window:** `{ts_str}`\n\n"
        f"**Lookup:** `{lookup_ms:.4f} ms`  |  "
        f"**LLM:** `{llm_ms_str}`  |  "
        f"**Sarvam TTS (`{TTS.model}`):** `{tts_ms:.2f} ms`  |  "
        f"**Total:** `{total_val:.2f} ms`"
    )

    return wav_path_out, f"{error_prefix}{answer_text}", verses_md, metrics_md, sla_footer_md, history


def sync_presets(sub_topic: str, lang: Lang):
    choices = preset_choices(sub_topic, lang)
    prompts = choices[1:]
    chip_updates = []
    for i in range(4):
        if i < len(prompts):
            chip_updates.append(gr.Button(value=prompts[i], visible=True))
        else:
            chip_updates.append(gr.Button(value="", visible=False))
    return (gr.Dropdown(choices=choices, value=SUMMARY_OPTION), *chip_updates)

def build_app() -> gr.Blocks:
    initial_sla_md = (
        "### SLA Telemetry — Awaiting first turn\n"
        f"Targets: Lookup <= `{SLA_LOOKUP_TARGET_MS:.1f} ms` | "
        f"LLM (`{SARVAM_CHAT_MODEL}`) <= `{SLA_LLM_TARGET_MS:.1f} ms` | "
        f"TTS <= `{SLA_TTS_TARGET_MS:.1f} ms` | "
        f"Total <= `{SLA_TOTAL_TARGET_MS:.1f} ms`"
    )

    with gr.Blocks(title="Tapas Vani — Nirupan Voice Assistant") as demo:
        sla_state = gr.State([])

        with gr.Row(equal_height=True):
            with gr.Column(scale=1, min_width=240):
                gr.Image(
                    value=Image.open(COVER_IMAGE_PATH),
                    show_label=False,
                    container=False,
                    interactive=False,
                    height=150,
                )
            with gr.Column(scale=3):
                gr.Markdown(
                    "## Tapas Vani — *Nirupan* Voice Assistant (Bhagavad Gita 17.14–16)\n"
                    "Sub-millisecond grounded routing (`mr` / `en` locked) with allowlisted slice prompts "
                    "(no free-text input). Select **Slice Summary** for `sub_topic_beats` playback or pick a "
                    f"validated question for grounded Q&A via `{SARVAM_CHAT_MODEL}` and Sarvam `bulbul:v3`."
                )

        with gr.Row():
            lang = gr.Radio(choices=["mr", "en"], value="mr", label="Language Lock")
            beat = gr.Radio(choices=BEAT_CHOICES, value="verse_takeaway", label="Discourse Beat")
            sub_topic = gr.Dropdown(
                choices=SUB_TOPIC_CHOICES,
                value="sharira_tapa",
                label="Tapas Slice",
            )

        question_dd = gr.Dropdown(
            choices=preset_choices("sharira_tapa", "mr"),
            value=SUMMARY_OPTION,
            label="Pre-Designed Question (or Slice Summary)",
            allow_custom_value=False,
        )

        with gr.Row():
            chip_1 = gr.Button(size="sm")
            chip_2 = gr.Button(size="sm")
            chip_3 = gr.Button(size="sm")
            chip_4 = gr.Button(size="sm")

        with gr.Row():
            run_btn = gr.Button("Speak", variant="primary")
            reset_btn = gr.Button("Reset to Summary")

        audio_out = gr.Audio(
            label="Synthesized Voice (Tapas Vani Audio Output)",
            type="filepath",
            autoplay=True,
        )
        answer_out = gr.Markdown(label="Spoken Response")
        caption_out = gr.Markdown(label="Grounded Verse Citation")
        metrics_out = gr.Markdown(label="Latency & Routing Metrics")

        gr.Markdown("---")
        with gr.Group(elem_id="sla-footer"):
            sla_out = gr.Markdown(value=initial_sla_md, label="SLA Metrics")

        chips = [chip_1, chip_2, chip_3, chip_4]
        for trigger in (sub_topic, lang):
            trigger.change(
                fn=sync_presets,
                inputs=[sub_topic, lang],
                outputs=[question_dd, *chips],
            )
        demo.load(
            fn=sync_presets,
            inputs=[sub_topic, lang],
            outputs=[question_dd, *chips],
        )
        for chip in chips:
            chip.click(fn=lambda label: label, inputs=[chip], outputs=[question_dd])

        reset_btn.click(fn=lambda: SUMMARY_OPTION, outputs=[question_dd])

        run_btn.click(
            fn=handle_turn,
            inputs=[question_dd, lang, beat, sub_topic, sla_state],
            outputs=[audio_out, answer_out, caption_out, metrics_out, sla_out, sla_state],
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
    )