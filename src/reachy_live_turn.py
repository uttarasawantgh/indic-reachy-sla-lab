from __future__ import annotations

import argparse
import array
import base64
import io
import os
import re
import wave
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

from src.nirupan_router import Beat, Lang, NirupanCardStore
from src.reachy_voice_bridge import run_voice_turn

REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / ".env")

SARVAM_TTS_URL = os.environ.get("SARVAM_TTS_URL", "https://api.sarvam.ai/text-to-speech")
TRAILING_SILENCE_MS = int(os.environ.get("SARVAM_TTS_TRAILING_SILENCE_MS", "300"))


def _chunk_tts_text(text: str, max_chars: int = 400) -> list[str]:
    """Split text into chunks <= max_chars on English/Devanagari sentence boundaries."""
    clean = " ".join((text or "").split())
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]

    parts = re.split(r"(?<=[.!?।॥])\s+", clean)
    chunks: list[str] = []
    cur = ""

    for part in parts:
        if not part:
            continue
        if len(part) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            for word in part.split():
                if len(cur) + len(word) + (1 if cur else 0) <= max_chars:
                    cur = f"{cur} {word}".strip()
                else:
                    if cur:
                        chunks.append(cur)
                    cur = word[:max_chars]
            continue

        if len(cur) + len(part) + (1 if cur else 0) <= max_chars:
            cur = f"{cur} {part}".strip()
        else:
            if cur:
                chunks.append(cur)
            cur = part

    if cur:
        chunks.append(cur)
    return chunks


def _concat_wav_chunks(
    wav_chunks: list[bytes],
    *,
    trailing_silence_ms: int = TRAILING_SILENCE_MS,
) -> bytes:
    """Concatenate PCM WAV chunks and append trailing silence so browser/audio players don't clip."""
    if not wav_chunks:
        raise ValueError("No WAV chunks to concatenate")

    params: tuple[int, int, int] | None = None
    frames_out: list[bytes] = []

    for i, chunk in enumerate(wav_chunks):
        with wave.open(io.BytesIO(chunk), "rb") as wf:
            cur_params = (wf.getnchannels(), wf.getsampwidth(), wf.getframerate())
            if params is None:
                params = cur_params
            elif cur_params != params:
                raise RuntimeError(
                    f"WAV chunk {i} format mismatch: expected {params}, got {cur_params}"
                )
            frames_out.append(wf.readframes(wf.getnframes()))

    assert params is not None
    nchannels, sampwidth, framerate = params

    out_buf = io.BytesIO()
    with wave.open(out_buf, "wb") as out_wf:
        out_wf.setnchannels(nchannels)
        out_wf.setsampwidth(sampwidth)
        out_wf.setframerate(framerate)
        for data in frames_out:
            out_wf.writeframes(data)
        if trailing_silence_ms > 0:
            silence_frames = int(framerate * (trailing_silence_ms / 1000.0))
            out_wf.writeframes(b"\x00" * (silence_frames * nchannels * sampwidth))

    return out_buf.getvalue()


def _wav_duration_sec(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        fr = wf.getframerate()
        return (wf.getnframes() / fr) if fr else 0.0


class SarvamReachyTTS:
    """Synthesizes locked mr-IN / en-IN speech via Sarvam TTS with chunking and trailing silence."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str | None = None,
        speaker_mr: str | None = None,
        speaker_en: str | None = None,
        sample_rate: int | None = None,
        max_chars: int | None = None,
        trailing_silence_ms: int | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("SARVAM_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("SARVAM_API_KEY is not set")

        self.model = model or os.environ.get("SARVAM_TTS_MODEL", "bulbul:v3")
        self.speaker_mr = speaker_mr or os.environ.get("SARVAM_TTS_SPEAKER_MR", "priya")
        self.speaker_en = speaker_en or os.environ.get("SARVAM_TTS_SPEAKER_EN", "ishita")
        self.sample_rate = int(sample_rate or os.environ.get("SARVAM_TTS_SAMPLE_RATE", "24000"))
        self.max_chars = int(max_chars or os.environ.get("SARVAM_TTS_MAX_CHARS", "400"))
        self.trailing_silence_ms = (
            TRAILING_SILENCE_MS if trailing_silence_ms is None else int(trailing_silence_ms)
        )

    def _synth_one(self, chunk: str, *, lang: Lang) -> bytes:
        target_lang = "mr-IN" if lang == "mr" else "en-IN"
        speaker = self.speaker_mr if lang == "mr" else self.speaker_en
        payload = {
            "inputs": [chunk],
            "target_language_code": target_lang,
            "speaker": speaker,
            "model": self.model,
            "speech_sample_rate": self.sample_rate,
            "enable_preprocessing": True,
        }
        headers = {
            "api-subscription-key": self.api_key,
            "Content-Type": "application/json",
        }
        resp = requests.post(SARVAM_TTS_URL, json=payload, headers=headers, timeout=30)
        if not resp.ok:
            raise RuntimeError(
                f"Sarvam TTS {resp.status_code} (model={self.model}, speaker={speaker}, "
                f"lang={target_lang}, sr={self.sample_rate}, chars={len(chunk)}): {resp.text}"
            )
        audios = (resp.json() or {}).get("audios") or []
        if not audios:
            raise RuntimeError(f"Sarvam TTS returned no audio: {resp.text}")
        return base64.b64decode(audios[0])

    def synthesize(self, text: str, *, lang: Lang) -> bytes:
        chunks = _chunk_tts_text(text, max_chars=self.max_chars)
        if not chunks:
            raise ValueError("Empty TTS text")

        wav_parts = [self._synth_one(c, lang=lang) for c in chunks]
        final_wav = _concat_wav_chunks(
            wav_parts,
            trailing_silence_ms=self.trailing_silence_ms,
        )
        print(
            f"[TTS DEBUG] lang={lang} chars={len(text)} chunks={len(chunks)} "
            f"bytes={len(final_wav)} dur={_wav_duration_sec(final_wav):.2f}s "
            f"pad_ms={self.trailing_silence_ms}"
        )
        return final_wav


class ReachyAudioSink:
    """Plays WAV bytes on Reachy Mini if SDK audio sink is available; falls back to disk/stdout."""

    def __init__(self, save_wav_path: Path | None = None) -> None:
        self.save_wav_path = save_wav_path
        self._reachy = self._try_connect_reachy()

    @staticmethod
    def _try_connect_reachy() -> Any:
        for mod_name, cls_name in (
            ("reachy_mini", "ReachyMini"),
            ("reachy_sdk", "ReachySDK"),
        ):
            try:
                mod = __import__(mod_name, fromlist=[cls_name])
                cls = getattr(mod, cls_name, None)
                if cls is not None:
                    return cls()
            except Exception:
                continue
        return None

    @staticmethod
    def _wav_to_pcm_f32(wav_bytes: bytes) -> tuple[int, list[float]]:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sr = wf.getframerate()
            sampwidth = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
        if sampwidth == 2:
            samples = array.array("h")
            samples.frombytes(frames)
            return sr, [s / 32768.0 for s in samples]
        return sr, []

    def play_wav(self, audio_bytes: bytes) -> None:
        if self.save_wav_path:
            self.save_wav_path.parent.mkdir(parents=True, exist_ok=True)
            self.save_wav_path.write_bytes(audio_bytes)

        if self._reachy is not None:
            for attr in ("play_audio", "audio_play", "push_audio"):
                fn = getattr(self._reachy, attr, None)
                if callable(fn):
                    try:
                        fn(audio_bytes)
                        return
                    except TypeError:
                        sr, pcm = self._wav_to_pcm_f32(audio_bytes)
                        if pcm:
                            fn(pcm, sr)
                            return
                    except Exception as exc:
                        print(f"[REACHY AUDIO WARN] {attr} failed: {exc}")

        print(
            f"[AUDIO FALLBACK] {len(audio_bytes)} WAV bytes ready"
            + (f" -> {self.save_wav_path}" if self.save_wav_path else "")
        )


class StdoutCaptionSink:
    def emit(self, payload: dict[str, Any]) -> None:
        print(
            "[CAPTION]",
            {
                "lang": payload["lang"],
                "sub_topic": payload["sub_topic"],
                "verses": payload["verses"],
                "ts": payload["timestamp_range_sec"],
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--lang", choices=["mr", "en"], required=True)
    parser.add_argument(
        "--beat",
        choices=["verse_takeaway", "core_story", "reflection"],
        default="verse_takeaway",
    )
    parser.add_argument("--save-wav", type=Path, default=Path("/tmp/reachy_turn.wav"))
    args = parser.parse_args()

    store = NirupanCardStore()
    tts = SarvamReachyTTS()
    audio = ReachyAudioSink(save_wav_path=args.save_wav)
    captions = StdoutCaptionSink()

    run_voice_turn(
        store,
        args.query,
        locked_lang=args.lang,
        beat=args.beat,
        tts=tts,
        audio_sink=audio,
        caption_sink=captions,
        on_metric=lambda m: print("[METRIC]", m),
    )


if __name__ == "__main__":
    main()