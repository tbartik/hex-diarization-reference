# hex-diarization-reference

Sanitized Python reference prototype for local post-recording speaker diarization on [Hex](https://github.com/anomalyco/hex) meeting recordings (shared for `anomalyco/hex#1261`).

## What it does

- **Local acoustic diarization (CPU-only):** Extracts 80-dim Kaldi-compatible log-mel filterbanks and 512-dim L2-normalized speaker embeddings using `3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx` via `onnxruntime` (`~28.2 MiB`, `~7-8s` for a 1-hour meeting on Apple Silicon CPU).
- **Two-stage agglomerative clustering:** Forms centroids from longer anchor turns (`>= 3.2s`), absorbs tiny residual clusters (`< 4.5s`), assigns shorter turns with temporal-continuity smoothing, and smooths isolated 1-turn islands.
- **Optional microphone-track clustering (`--cluster-mic`):** Runs the same embedding + clustering pass on `microphone.wav` for in-room meetings where one laptop records multiple people in the room.
- **Persistent cross-meeting voice profiles (`voices.json`):** Name a voice cluster once (`hex-diarizer voices label <meeting> SPEAKER_01 "Anna"`), and future meetings automatically match that voiceprint when cosine similarity exceeds the threshold (default `0.62`).
- **Separate, confirmable transcript name-mapping pass:** Scans the diarized transcript for clear English and German self-introductions (`"Hi, I'm Anna"`, `"Hallo, ich heiße Lukas"`) and direct-address handoffs (`"Thanks, Maria"`), writing evidence-backed proposals to `speaker_name_proposals.json` without auto-applying them.
- **Non-destructive by default:** Never modifies Hex's original `transcript.ndjson` or `transcript.md`; writes sidecar files (`transcript.speakers.ndjson`, `transcript.speakers.md`, `voice_clusters.json`, `speaker_name_proposals.json`).

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# Diarize the latest completed Hex meeting (remote system.wav track)
hex-diarizer diarize latest

# Diarize an in-room meeting (also cluster microphone.wav)
hex-diarizer diarize latest --cluster-mic

# Label a speaker cluster once so future calls recognise that voice
hex-diarizer voices label latest SPEAKER_01 "Anna"
hex-diarizer voices list

# Inspect transcript-based name proposals (never auto-applied)
hex-diarizer propose-names latest
# After setting "confirmed": true on proposals you agree with:
hex-diarizer apply-names latest
```

## Running the tests and synthetic fixtures

No private recordings or model downloads are required to run the deterministic unit and end-to-end fixture suite:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

To also run the live ONNX embedder smoke test (downloads the `28.2 MiB` CAM++ model on first run):

```bash
HEX_DIARIZER_INTEGRATION=1 PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Model & license note

- Default model: `3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx` (Alibaba DAMO Academy / ModelScope 3D-Speaker CAM++, redistributed in ONNX format by `k2-fsa/sherpa-onnx`).
- Upstream 3D-Speaker code is Apache-2.0, while the VoxCeleb training dataset is CC BY-SA 4.0. This prototype downloads the model on demand to `~/.local/share/hex-diarizer/models/` and does not bundle model weights.