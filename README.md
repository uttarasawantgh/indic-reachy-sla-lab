# Tapas Vani (`indic-reachy-sla-lab`)

Gradio web application and Nirupan card pipeline for **Tapas Vani**, built on top of the `indic-reachy-sla-lab` codebase. It pairs the Gradio frontend (`app.py`) and routing/voice-bridge modules (`src/nirupan_router.py`, `src/reachy_live_turn.py`, `src/reachy_voice_bridge.py`) with `data/nirupan_cards.json`, runtime YAML configs (`config/models.yaml`, `config/slos.yaml`, `config/voices.yaml`), and offline Sarvam 105B transcription/card-preparation scripts.

Live Link on Render: https://indic-reachy-sla-lab.onrender.com/
Demo Link on Youtube: https://youtu.be/rqxlt9xFBH0

## Sarvam AI Products Used

* **Sarvam 105B (`sarvam-105b`):** Used for grounded Q&A across allowlisted Bhagavad Gita (17.14–16) Nirupan slice prompts and offline card preparation/cleanup.
* **Sarvam Bulbul v3 (`bulbul:v3`):** Text-to-Speech (TTS) synthesis for natural bilingual audio playback (`24000 Hz`, max `400` chars/chunk):
  * Marathi (`mr`) speaker: `priya`
  * English (`en`) speaker: `ishita`
* **Sarvam Python SDK (`sarvamai>=0.1.52`):** Used for API integration alongside `SARVAM_API_KEY`.

## Prerequisites & Environment Setup

Before running the app or offline scripts, set your `SARVAM_API_KEY` environment variable (do **not** commit real API keys to Git):

```bash
export SARVAM_API_KEY="your_sarvam_api_key_here"
```

* **Local `.env`:** If you use a local `.env` file during development, ensure it stays listed in `.gitignore`.
* **Render deployment:** Add `SARVAM_API_KEY` (and any other required keys) under **Environment** in your Render Web Service settings before starting the service.

## Audio Sample Setup (Offline Transcription & Cleanup)

Before running the offline preparation pipeline, create your own sample audio file at:

```text
workloads/audio_samples/test_audio.mp3
```

This file is intended to be consumed by `src/build_nirupan_cards.py` and `src/normalize_nirupan_cards.py` (alongside `src/transcribe_nirupan_batch.py` where applicable) for transcription prep and cleanup.

```bash
mkdir -p workloads/audio_samples
# Place or record your sample audio at workloads/audio_samples/test_audio.mp3
```

## Project Layout

```text
indic-reachy-sla-lab/
├── app.py
├── tapas_vani_cover.jpeg
├── requirements.txt
├── config/
│   ├── models.yaml
│   ├── slos.yaml
│   └── voices.yaml
├── data/
│   └── nirupan_cards.json
├── src/
│   ├── __init__.py
│   ├── nirupan_router.py
│   ├── reachy_live_turn.py
│   ├── reachy_voice_bridge.py
│   ├── transcribe_nirupan_batch.py
│   ├── build_nirupan_cards.py
│   └── normalize_nirupan_cards.py
└── workloads/
    └── audio_samples/
        └── test_audio.mp3
```

## Running Locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export SARVAM_API_KEY="your_sarvam_api_key_here"
python app.py
```

## Deploying on Render (Free Web Service)

1. Connect the GitHub repository (`uttarasawantgh/indic-reachy-sla-lab`, branch `main`) to a Render Web Service.
2. Set build command: `pip install -r requirements.txt`
3. Set start command to bind to Render's dynamic `$PORT` (for example, `python app.py --server-name 0.0.0.0 --server-port $PORT` if supported by `app.py`).
4. Add `SARVAM_API_KEY` in the Render **Environment** tab and deploy.
5. Render Live Link https://indic-reachy-sla-lab.onrender.com/
6. Youtube Demo Link https://youtu.be/rqxlt9xFBH0

## Acknowledgements

* **Gemini:** Troubleshooting support during repository cleanup, Git/branch reconciliation, runtime dependency checks, and deployment preparation.
