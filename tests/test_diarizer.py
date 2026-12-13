"""Deterministic unit and synthetic-fixture tests for hex-diarization-reference."""

from __future__ import annotations

import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hex_diarizer.audio_diarizer import (
    SpeakerEmbedder,
    VoiceProfileStore,
    cluster_utterance_embeddings,
    compute_kaldi_fbank,
    load_wav_f32,
)
from hex_diarizer.name_suggester import (
    apply_confirmed_name_map,
    propose_speaker_names_from_transcript,
)
from hex_diarizer.pipeline import apply_names_to_meeting, diarize_meeting


def _write_wav_f32(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    raw = samples.astype("<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, sr, sr * 4, 4, 32)
    header = b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(raw)) + b"WAVE"
    path.write_bytes(header + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(raw)) + raw)


class _DeterministicFakeEmbedder:
    """Maps distinct synthetic frequencies in WAV windows to repeatable 512-dim unit vectors."""

    def __init__(self) -> None:
        rng = np.random.default_rng(123)
        self.basis = {}
        for key in (220, 440, 660):
            v = rng.standard_normal(512).astype(np.float32)
            self.basis[key] = v / np.linalg.norm(v)

    def embed_window(self, audio: np.ndarray, start_ms: int, end_ms: int, sample_rate: int = 16000) -> np.ndarray:
        s = int(start_ms * sample_rate // 1000)
        e = int(end_ms * sample_rate // 1000)
        seg = audio[s:e]
        spec = np.abs(np.fft.rfft(seg))
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / sample_rate)
        peak_hz = float(freqs[int(np.argmax(spec))])
        nearest = min(self.basis, key=lambda f: abs(f - peak_hz))
        return self.basis[nearest].copy()


def _make_tone(freq_hz: float, dur_sec: float, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0, dur_sec, int(dur_sec * sr), endpoint=False, dtype=np.float32)
    return 0.25 * np.sin(2.0 * np.pi * freq_hz * t)


class TestHexDiarizationReference(unittest.TestCase):
    def test_wav_and_kaldi_fbank(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "sample.wav"
            tone = _make_tone(220.0, 1.5)
            _write_wav_f32(wav, tone)
            loaded, sr = load_wav_f32(wav)
            self.assertEqual(sr, 16000)
            self.assertTrue(np.allclose(loaded, tone, atol=1e-5))
            fbank = compute_kaldi_fbank(loaded)
            self.assertEqual(fbank.shape[1], 80)
            self.assertTrue(np.allclose(fbank.mean(axis=0), 0.0, atol=1e-4))

    def test_end_to_end_remote_call_and_cross_meeting_voice_memory(self) -> None:
        embedder = _DeterministicFakeEmbedder()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            voices_path = root / "voices.json"

            # Meeting 1: two remote speakers (220Hz and 440Hz) + local mic
            m1 = root / "meeting-001"
            m1.mkdir()
            (m1 / "manifest.json").write_text(json.dumps({
                "id": "meeting-001", "title": "Weekly Sync", "status": "complete",
                "created_at_ms": 1700000000000, "duration_ms": 15000,
            }))
            entries_1 = [
                {"source": "system", "start_ms": 0, "end_ms": 4000, "text": "Hi, my name is Anna."},
                {"source": "microphone", "start_ms": 4500, "end_ms": 6000, "text": "Welcome everyone."},
                {"source": "system", "start_ms": 6500, "end_ms": 10500, "text": "Hallo, ich bin Lukas."},
                {"source": "system", "start_ms": 11000, "end_ms": 12200, "text": "Agreed."},
            ]
            orig_ndjson = "\n".join(json.dumps(e) for e in entries_1) + "\n"
            (m1 / "transcript.ndjson").write_text(orig_ndjson)
            audio = np.zeros(16000 * 15, dtype=np.float32)
            audio[0 : 16000 * 4] = _make_tone(220.0, 4.0)
            audio[int(6.5 * 16000) : int(10.5 * 16000)] = _make_tone(440.0, 4.0)
            audio[11 * 16000 : int(12.2 * 16000)] = _make_tone(220.0, 1.2)
            _write_wav_f32(m1 / "system.wav", audio)

            res1 = diarize_meeting(str(m1), voices_path=voices_path, embedder=embedder)
            # Original transcript is untouched
            self.assertEqual((m1 / "transcript.ndjson").read_text(), orig_ndjson)
            # Anonymous clusters assigned first
            self.assertEqual(res1["cluster_map"], {"SPEAKER_01": "SPEAKER_01", "SPEAKER_02": "SPEAKER_02"})
            # Transcript proposals detected both EN and DE self-intros, unconfirmed
            self.assertEqual(res1["name_proposals"]["SPEAKER_01"]["proposed_name"], "Anna")
            self.assertEqual(res1["name_proposals"]["SPEAKER_02"]["proposed_name"], "Lukas")
            self.assertFalse(res1["name_proposals"]["SPEAKER_01"]["confirmed"])

            # User confirms Anna and saves voiceprint
            applied = apply_names_to_meeting(
                str(m1),
                {"SPEAKER_01": {"proposed_name": "Anna", "confirmed": True}},
                voices_path=voices_path,
                save_voices=True,
            )
            self.assertEqual(applied, {"SPEAKER_01": "Anna"})

            # Meeting 2: Anna speaks again -> automatically recognized from voices.json!
            m2 = root / "meeting-002"
            m2.mkdir()
            (m2 / "manifest.json").write_text(json.dumps({
                "id": "meeting-002", "title": "Follow-up", "status": "complete",
                "created_at_ms": 1700003600000, "duration_ms": 10000,
            }))
            entries_2 = [
                {"source": "system", "start_ms": 0, "end_ms": 4000, "text": "Let's review the checklist."},
                {"source": "system", "start_ms": 4500, "end_ms": 8500, "text": "Looks good to me."},
            ]
            (m2 / "transcript.ndjson").write_text("\n".join(json.dumps(e) for e in entries_2) + "\n")
            audio2 = np.zeros(16000 * 10, dtype=np.float32)
            audio2[0 : 4 * 16000] = _make_tone(220.0, 4.0)
            audio2[int(4.5 * 16000) : int(8.5 * 16000)] = _make_tone(660.0, 4.0)
            _write_wav_f32(m2 / "system.wav", audio2)

            res2 = diarize_meeting(str(m2), voices_path=voices_path, embedder=embedder)
            self.assertEqual(res2["cluster_map"]["SPEAKER_01"], "Anna")
            self.assertEqual(res2["cluster_map"]["SPEAKER_02"], "SPEAKER_02")

    def test_in_room_microphone_track_clustering(self) -> None:
        embedder = _DeterministicFakeEmbedder()
        with tempfile.TemporaryDirectory() as td:
            m = Path(td) / "room-meeting"
            m.mkdir()
            (m / "manifest.json").write_text(json.dumps({
                "id": "room-meeting", "title": "Room Session", "status": "complete",
                "created_at_ms": 1700007200000, "duration_ms": 10000,
            }))
            entries = [
                {"source": "microphone", "start_ms": 0, "end_ms": 4000, "text": "Hi, I'm Clara."},
                {"source": "microphone", "start_ms": 4500, "end_ms": 8500, "text": "Danke, Clara. Hier ist Jonas."},
            ]
            (m / "transcript.ndjson").write_text("\n".join(json.dumps(e) for e in entries) + "\n")
            mic_audio = np.zeros(16000 * 10, dtype=np.float32)
            mic_audio[0 : 4 * 16000] = _make_tone(220.0, 4.0)
            mic_audio[int(4.5 * 16000) : int(8.5 * 16000)] = _make_tone(440.0, 4.0)
            _write_wav_f32(m / "microphone.wav", mic_audio)

            res = diarize_meeting(str(m), voices_path=Path(td) / "v.json", cluster_mic=True, embedder=embedder)
            self.assertEqual(set(res["cluster_map"].keys()), {"SPEAKER_01", "SPEAKER_02"})
            rows = [json.loads(l) for l in (m / "transcript.speakers.ndjson").read_text().splitlines() if l.strip()]
            # Original capture source metadata preserved!
            self.assertEqual([r["source"] for r in rows], ["microphone", "microphone"])
            self.assertEqual([r["speaker"] for r in rows], ["SPEAKER_01", "SPEAKER_02"])
            self.assertEqual(res["name_proposals"]["SPEAKER_01"]["proposed_name"], "Clara")

    @unittest.skipUnless(os.environ.get("HEX_DIARIZER_INTEGRATION") == "1", "requires ONNX model download")
    def test_live_onnx_embedder(self) -> None:
        emb = SpeakerEmbedder().embed_samples(_make_tone(220.0, 1.5))
        self.assertEqual(emb.shape, (512,))
        self.assertTrue(np.isclose(np.linalg.norm(emb), 1.0, atol=1e-4))


if __name__ == "__main__":
    unittest.main()