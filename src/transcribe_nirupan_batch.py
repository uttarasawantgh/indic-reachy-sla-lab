import os
import time
from pathlib import Path
from dotenv import load_dotenv
from sarvamai import SarvamAI

# Explicitly point to repo-root .env so running from any cwd still works
REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / ".env")

api_key = os.environ.get("SARVAM_API_KEY")
if not api_key:
    raise RuntimeError(f"SARVAM_API_KEY missing in {REPO_ROOT / '.env'} or environment")

#client = SarvamAI(api_subscription_key=api_key)

AUDIO_PATH = Path("workloads/audio_samples/AUD-20261217-WA0007.mp3")
OUT_DIR = Path("data/transcripts/gita_17_14_16_batch")
OUT_DIR.mkdir(parents=True, exist_ok=True)

client = SarvamAI(api_subscription_key=os.environ["SARVAM_API_KEY"])

job = client.speech_to_text_job.create_job(
    model="saaras:v4",
    mode="transcribe",
    language_code="mr-IN",
    with_diarization=True,
    num_speakers=1,
    keyterms=["भगवद्गीता", "अध्याय १७", "तप", "शरीर", "वाङ्मय", "मानस"],
)

job.upload_files(file_paths=[str(AUDIO_PATH)])
job.start()

while True:
    status = job.get_status()
    state = getattr(status, "job_state", None) or str(status)
    print("Job status:", state)
    if str(state).lower() in {"completed", "failed", "succeeded"}:
        break
    time.sleep(10)

job.download_outputs(output_dir=str(OUT_DIR))
print(f"Saved batch outputs to {OUT_DIR}")