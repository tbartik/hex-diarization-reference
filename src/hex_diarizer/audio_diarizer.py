"""Acoustic speaker embedding extraction (3D-Speaker CAM++ ONNX), clustering, and voice profiles."""

from __future__ import annotations

import json
import os
import struct
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
)
DEFAULT_MODEL_PATH = (
    Path.home()
    / ".local/share/hex-diarizer/models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
)
DEFAULT_VOICES_PATH = Path.home() / ".local/share/hex-diarizer/voices.json"


def write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def ensure_model(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Download the CAM++ ONNX model on demand if not already cached."""
    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".onnx.tmp")
    urllib.request.urlretrieve(MODEL_URL, tmp_path)
    tmp_path.replace(model_path)
    return model_path


def load_wav_f32(path: Path) -> Tuple[np.ndarray, int]:
    """Read a 16kHz WAVE_FORMAT_IEEE_FLOAT (fmt=3 or 65534) or PCM16 WAV file as mono float32."""
    with open(path, "rb") as f:
        riff = f.read(12)
        if len(riff) < 12 or riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
            raise ValueError(f"Not a valid WAVE file: {path}")
        audio_format = None
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                raise ValueError(f"No data chunk found in {path}")
            cid, csize = struct.unpack("<4sI", hdr)
            if cid == b"fmt ":
                fmt_bytes = f.read(csize)
                if len(fmt_bytes) != csize or csize < 16:
                    raise ValueError("Truncated WAVE format chunk")
                fmt_tag, channels, sample_rate, _br, block_align, bits_per_sample = struct.unpack(
                    "<HHIIHH", fmt_bytes[:16]
                )
                if fmt_tag == 65534:
                    if csize < 40 or fmt_bytes[26:40] != bytes.fromhex("000000001000800000aa00389b71"):
                        raise ValueError("Unsupported WAVE extensible subtype")
                    fmt_tag = struct.unpack("<H", fmt_bytes[24:26])[0]
                if (fmt_tag, bits_per_sample) not in ((3, 32), (1, 16)):
                    raise ValueError(f"Unsupported WAVE format {fmt_tag}/{bits_per_sample}")
                if channels < 1 or sample_rate < 1 or block_align != channels * bits_per_sample // 8:
                    raise ValueError("Invalid WAVE channel or sample format")
                audio_format = (fmt_tag, channels, sample_rate, bits_per_sample, block_align)
                if csize & 1:
                    f.seek(1, 1)
            elif cid == b"data":
                if audio_format is None:
                    raise ValueError("WAVE data precedes format chunk")
                fmt_tag, channels, sample_rate, bits_per_sample, block_align = audio_format
                raw = f.read(csize)
                if len(raw) != csize or csize % block_align:
                    raise ValueError("Truncated WAVE data chunk")
                if bits_per_sample == 32:
                    samples = np.frombuffer(raw, dtype="<f4")
                else:
                    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                samples = samples.reshape(-1, channels).mean(axis=1)
                if not np.all(np.isfinite(samples)):
                    raise ValueError("WAVE contains non-finite samples")
                return samples, sample_rate
            else:
                f.seek(csize + (csize & 1), 1)


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 1127.0 * np.log(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (np.exp(np.asarray(mel) / 1127.0) - 1.0)


def _build_mel_filterbank(
    sr: int = 16000, n_fft: int = 512, n_mels: int = 80, fmin: float = 20.0, fmax: float = 7600.0
) -> np.ndarray:
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        fl, fc, fr = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        left = (fft_freqs - fl) / (fc - fl + 1e-10)
        right = (fr - fft_freqs) / (fr - fc + 1e-10)
        fb[m] = np.maximum(0.0, np.minimum(left, right))
    return fb


_MEL_FB = _build_mel_filterbank()
_POVEY_WIN = ((0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(400) / 399.0)) ** 0.85).astype(np.float32)


def compute_kaldi_fbank(samples: np.ndarray) -> np.ndarray:
    """Compute 80-dim Kaldi-compatible log-mel filterbank features with global-mean CMN."""
    if len(samples) < 400:
        samples = np.pad(samples, (0, 400 - len(samples)))
    n_frames = 1 + (len(samples) - 400) // 160
    strides = (samples.strides[0] * 160, samples.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        samples, shape=(n_frames, 400), strides=strides
    ).copy()
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] *= 1.0 - 0.97
    frames *= _POVEY_WIN
    spec = np.abs(np.fft.rfft(frames, n=512, axis=1)) ** 2
    mel = np.log(np.maximum(spec @ _MEL_FB.T, 1e-10))
    mel -= mel.mean(axis=0, keepdims=True)
    return mel.astype(np.float32)


class SpeakerEmbedder:
    """Extracts L2-normalized 512-dim speaker embeddings from 16kHz audio slices."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH, intra_op_threads: int = 4):
        resolved = ensure_model(model_path)
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = intra_op_threads
        self.session = ort.InferenceSession(
            str(resolved), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def embed_samples(self, samples: np.ndarray) -> np.ndarray:
        if samples.size == 0:
            return np.zeros(512, dtype=np.float32)
        rms = float(np.sqrt(np.mean(samples**2)) + 1e-10)
        if rms < 1e-5:
            return np.zeros(512, dtype=np.float32)
        fbank = compute_kaldi_fbank(samples)[None, :, :]
        emb = self.session.run(None, {self.input_name: fbank})[0][0]
        norm = float(np.linalg.norm(emb))
        if norm < 1e-10:
            return np.zeros(512, dtype=np.float32)
        return (emb / norm).astype(np.float32)

    def embed_window(
        self,
        audio: np.ndarray,
        start_ms: int,
        end_ms: int,
        sample_rate: int = 16000,
        min_window_ms: int = 1200,
    ) -> np.ndarray:
        if sample_rate != 16000:
            raise ValueError(f"Speaker model requires 16000 Hz audio, got {sample_rate} Hz")
        dur = max(0, end_ms - start_ms)
        pad_ms = max(0, (min_window_ms - dur) // 2) if dur < min_window_ms else 0
        s_idx = max(0, int((start_ms - pad_ms) * sample_rate // 1000))
        e_idx = min(len(audio), int((end_ms + pad_ms) * sample_rate // 1000))
        if e_idx <= s_idx:
            return np.zeros(512, dtype=np.float32)
        return self.embed_samples(audio[s_idx:e_idx])


@dataclass
class VoiceCluster:
    cluster_id: str
    centroid: np.ndarray
    segment_indices: List[int]
    total_duration_ms: int
    source: str = "system"
    matched_profile_name: Optional[str] = None
    matched_profile_score: float = 0.0


def cluster_utterance_embeddings(
    entries: List[dict],
    embeddings: List[Optional[np.ndarray]],
    similarity_threshold: float = 0.56,
    min_anchor_duration_ms: int = 3200,
    max_speakers: int = 10,
    target_source: str = "system",
    id_prefix: str = "SPEAKER_",
    start_index: int = 1,
) -> Tuple[List[Optional[str]], Dict[str, VoiceCluster]]:
    """
    Two-stage agglomerative centroid clustering for a single capture source ('system' or 'microphone'):
      1. Anchor utterances (>= min_anchor_duration_ms) form voice centroids; tiny clusters (< 4.5s)
         are absorbed into the closest major cluster when cosine similarity >= 0.35.
      2. Shorter utterances are assigned to the nearest centroid with a temporal-continuity bonus.
      3. Isolated 1-utterance islands (<= 3.5s) surrounded by the same speaker within 2.5s are smoothed.
    """
    anchor_indices = [
        idx
        for idx, (entry, emb) in enumerate(zip(entries, embeddings))
        if entry.get("source") == target_source
        and emb is not None
        and float(np.linalg.norm(emb)) >= 0.5
        and (int(entry["end_ms"]) - int(entry["start_ms"])) >= min_anchor_duration_ms
    ]
    if not anchor_indices:
        anchor_indices = [
            idx
            for idx, (entry, emb) in enumerate(zip(entries, embeddings))
            if entry.get("source") == target_source
            and emb is not None
            and float(np.linalg.norm(emb)) > 0.5
        ]

    clusters: List[List[int]] = [[i] for i in anchor_indices]

    def get_centroid(member_idxs: List[int]) -> np.ndarray:
        vecs = []
        for m in member_idxs:
            v = embeddings[m]
            if v is not None:
                dur = max(500, int(entries[m]["end_ms"]) - int(entries[m]["start_ms"]))
                vecs.append(v * dur)
        if not vecs:
            return np.zeros(512, dtype=np.float32)
        c = np.sum(vecs, axis=0)
        n = float(np.linalg.norm(c))
        return (c / n).astype(np.float32) if n > 1e-9 else np.zeros(512, dtype=np.float32)

    def cluster_dur(member_idxs: List[int]) -> int:
        return sum(int(entries[m]["end_ms"]) - int(entries[m]["start_ms"]) for m in member_idxs)

    while len(clusters) > 1:
        centroids = [get_centroid(c) for c in clusters]
        best_sim = -1.0
        best_pair = (-1, -1)
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                sim = float(centroids[i] @ centroids[j])
                if abs(min(clusters[j]) - max(clusters[i])) <= 2:
                    gap = abs(
                        int(entries[min(clusters[j])]["start_ms"])
                        - int(entries[max(clusters[i])]["end_ms"])
                    )
                    if gap <= 2000:
                        sim += 0.08
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (i, j)
        if best_sim < similarity_threshold and len(clusters) <= max_speakers:
            break
        i, j = best_pair
        clusters[i].extend(clusters[j])
        clusters.pop(j)

        major = [c for c in clusters if cluster_dur(c) >= 4500]
        minor = [c for c in clusters if cluster_dur(c) < 4500]
        if major and minor:
            kept_minor = []
            for mc in minor:
                mc_cent = get_centroid(mc)
                sims_to_major = [
                    (float(get_centroid(major[k]) @ mc_cent), k) for k in range(len(major))
                ]
                best_sim_m, best_m = max(sims_to_major)
                if best_sim_m >= 0.35 or len(major) >= max_speakers:
                    major[best_m].extend(mc)
                else:
                    kept_minor.append(mc)
            clusters = major + kept_minor

    clusters.sort(key=lambda c: min(c))

    voice_clusters: Dict[str, VoiceCluster] = {}
    assignments: List[Optional[str]] = [None] * len(entries)

    for c_idx, member_idxs in enumerate(clusters, start_index):
        cid = f"{id_prefix}{c_idx:02d}"
        voice_clusters[cid] = VoiceCluster(
            cluster_id=cid,
            centroid=get_centroid(member_idxs),
            segment_indices=list(member_idxs),
            total_duration_ms=cluster_dur(member_idxs),
            source=target_source,
        )
        for m in member_idxs:
            assignments[m] = cid

    cids = list(voice_clusters.keys())
    if cids:
        centroid_matrix = np.stack([voice_clusters[cid].centroid for cid in cids], axis=0)
        for idx, (entry, emb) in enumerate(zip(entries, embeddings)):
            if entry.get("source") != target_source or assignments[idx] is not None:
                continue
            if emb is None or float(np.linalg.norm(emb)) < 0.5:
                continue
            sims = (centroid_matrix @ emb).copy()
            dur = int(entry["end_ms"]) - int(entry["start_ms"])
            bonus = 0.14 if dur < 1500 else 0.08
            for neighbor in (idx - 1, idx + 1):
                if 0 <= neighbor < len(entries) and assignments[neighbor] in voice_clusters:
                    gap = min(
                        abs(int(entry["start_ms"]) - int(entries[neighbor]["end_ms"])),
                        abs(int(entries[neighbor]["start_ms"]) - int(entry["end_ms"])),
                    )
                    if gap <= 3000:
                        sims[cids.index(assignments[neighbor])] += bonus
            chosen_cid = cids[int(np.argmax(sims))]
            assignments[idx] = chosen_cid

        for idx in range(1, len(entries) - 1):
            if entries[idx].get("source") != target_source:
                continue
            prev_cid, curr_cid, next_cid = assignments[idx - 1], assignments[idx], assignments[idx + 1]
            dur = int(entries[idx]["end_ms"]) - int(entries[idx]["start_ms"])
            if (
                prev_cid
                and prev_cid == next_cid
                and curr_cid != prev_cid
                and dur <= 3500
                and (int(entries[idx]["start_ms"]) - int(entries[idx - 1]["end_ms"])) <= 2500
                and (int(entries[idx + 1]["start_ms"]) - int(entries[idx]["end_ms"])) <= 2500
            ):
                assignments[idx] = prev_cid

    for cid, cluster in voice_clusters.items():
        cluster.segment_indices = [i for i, assigned in enumerate(assignments) if assigned == cid]
        cluster.total_duration_ms = cluster_dur(cluster.segment_indices)
        cluster.centroid = get_centroid(cluster.segment_indices)
    voice_clusters = {cid: c for cid, c in voice_clusters.items() if c.segment_indices}
    return assignments, voice_clusters


class VoiceProfileStore:
    """Persists named 512-dim speaker voiceprints across meetings."""

    def __init__(self, path: Path = DEFAULT_VOICES_PATH):
        self.path = path
        self.profiles: Dict[str, Dict] = {}
        self.load()

    def load(self) -> None:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.profiles = data.get("profiles", {})
            except Exception:
                self.profiles = {}

    def save(self) -> None:
        payload = {"version": 1, "profiles": self.profiles}
        write_text_atomic(self.path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    def match(self, embedding: np.ndarray, min_score: float = 0.62) -> Tuple[Optional[str], float]:
        best_name: Optional[str] = None
        best_score = -1.0
        for name, info in self.profiles.items():
            vec = np.asarray(info["embedding"], dtype=np.float32)
            if vec.shape != embedding.shape or not np.all(np.isfinite(vec)):
                continue
            norm = float(np.linalg.norm(vec))
            if norm > 1e-9:
                vec = vec / norm
            score = float(vec @ embedding)
            if score > best_score:
                best_score = score
                best_name = name
        if best_score >= min_score:
            return best_name, best_score
        return None, best_score

    def update_profile(self, name: str, embedding: np.ndarray, duration_ms: int) -> None:
        if not name or name in ("Them", "You") or name.startswith("SPEAKER_"):
            return
        norm = float(np.linalg.norm(embedding))
        if norm < 0.5 or duration_ms < 2000:
            return
        vec = (embedding / norm).astype(np.float32)
        if name in self.profiles:
            old_vec = np.asarray(self.profiles[name]["embedding"], dtype=np.float32)
            old_dur = int(self.profiles[name].get("total_duration_ms", 5000))
            w_old = min(old_dur, 60000)
            w_new = min(duration_ms, 30000)
            merged = old_vec * w_old + vec * w_new
            merged_norm = float(np.linalg.norm(merged))
            if merged_norm > 1e-9:
                vec = (merged / merged_norm).astype(np.float32)
            total_dur = old_dur + duration_ms
        else:
            total_dur = duration_ms
        self.profiles[name] = {
            "embedding": [round(float(x), 6) for x in vec],
            "total_duration_ms": total_dur,
        }

    def rename_profile(self, old_name: str, new_name: str) -> None:
        if old_name not in self.profiles:
            raise KeyError(f"Unknown voice profile: {old_name}")
        if not new_name.strip():
            raise ValueError("New name must be non-empty")
        self.profiles[new_name.strip()] = self.profiles.pop(old_name)

    def delete_profile(self, name: str) -> bool:
        return self.profiles.pop(name, None) is not None