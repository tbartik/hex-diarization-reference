"""Non-destructive post-recording diarization pipeline for Hex meeting directories."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .audio_diarizer import (
    DEFAULT_VOICES_PATH,
    SpeakerEmbedder,
    VoiceCluster,
    VoiceProfileStore,
    cluster_utterance_embeddings,
    load_wav_f32,
    write_text_atomic,
)
from .name_suggester import apply_confirmed_name_map, propose_speaker_names_from_transcript

DEFAULT_HEX_MEETINGS_DIR = Path.home() / "Library/Application Support/hex/meetings"


def format_mmss(ms: int) -> str:
    total_sec = max(0, int(ms) // 1000)
    hh, rem = divmod(total_sec, 3600)
    mm, ss = divmod(rem, 60)
    return f"{hh}:{mm:02d}:{ss:02d}" if hh > 0 else f"{mm:02d}:{ss:02d}"


def resolve_meeting_dir(
    meeting_id_or_path: str = "latest",
    meetings_root: Path = DEFAULT_HEX_MEETINGS_DIR,
) -> Path:
    cand = Path(meeting_id_or_path).expanduser()
    if cand.is_dir() and (cand / "manifest.json").exists():
        return cand
    if not meetings_root.exists():
        raise FileNotFoundError(f"Hex meetings directory not found: {meetings_root}")
    dirs = sorted(
        [d for d in meetings_root.iterdir() if d.is_dir() and (d / "manifest.json").exists()],
        key=lambda d: d.name,
        reverse=True,
    )
    if meeting_id_or_path == "latest":
        for d in dirs:
            try:
                status = json.loads((d / "manifest.json").read_text(encoding="utf-8")).get("status")
            except (OSError, ValueError):
                continue
            if status == "complete" and (d / "transcript.ndjson").exists():
                return d
        raise FileNotFoundError(f"No completed meeting with transcript.ndjson in {meetings_root}")
    exact = meetings_root / meeting_id_or_path
    if exact in dirs:
        return exact
    matches = [d for d in dirs if d.name.startswith(meeting_id_or_path)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous meeting prefix: {meeting_id_or_path}")
    raise FileNotFoundError(f"No meeting matching '{meeting_id_or_path}' in {meetings_root}")


def render_speakers_md(
    manifest: dict,
    entries: List[dict],
    speakers: List[str],
    max_merge_gap_ms: int = 8000,
) -> str:
    title = manifest.get("title") or "Meeting"
    created_ms = int(manifest.get("created_at_ms", 0))
    duration_ms = int(manifest.get("duration_ms", 0))
    dt_str = datetime.fromtimestamp(created_ms / 1000.0).strftime("%Y-%m-%d %H:%M") if created_ms else "Unknown"
    lines = [
        f"# {title}",
        "",
        f"- **Date:** {dt_str}",
        f"- **Duration:** {format_mmss(duration_ms)}",
        f"- **Speakers:** {', '.join(sorted(set(speakers)))}",
        "",
        "## Transcript",
        "",
    ]

    merged: List[Tuple[str, int, List[str], int]] = []
    for entry, spk in zip(entries, speakers):
        txt = str(entry.get("text", "")).strip()
        if not txt:
            continue
        start_ms = int(entry["start_ms"])
        end_ms = int(entry["end_ms"])
        if merged and merged[-1][0] == spk and (start_ms - merged[-1][1]) <= max_merge_gap_ms:
            merged[-1][2].append(txt)
            merged[-1] = (spk, end_ms, merged[-1][2], merged[-1][3])
        else:
            merged.append((spk, end_ms, [txt], start_ms))

    for spk, _end, texts, first_start in merged:
        lines.append(f"**{spk}** · {format_mmss(first_start)}")
        lines.append(" ".join(texts))
        lines.append("")
    return "\n".join(lines)


def diarize_meeting(
    meeting_id_or_path: str = "latest",
    *,
    meetings_root: Path = DEFAULT_HEX_MEETINGS_DIR,
    voices_path: Path = DEFAULT_VOICES_PATH,
    similarity_threshold: float = 0.56,
    voice_match_threshold: float = 0.62,
    max_speakers: int = 10,
    cluster_mic: bool = False,
    self_label: str = "You",
    embedder: Optional[SpeakerEmbedder] = None,
) -> dict:
    """
    Run local acoustic diarization on a completed Hex meeting directory.
    Writes sidecar artifacts without modifying Hex's original transcript files:
      - transcript.speakers.ndjson
      - transcript.speakers.md
      - voice_clusters.json (centroids + metadata for later voice labeling)
      - speaker_name_proposals.json (if clear EN/DE name clues were found; never auto-applied)
    """
    meeting_dir = resolve_meeting_dir(meeting_id_or_path, meetings_root=meetings_root)
    manifest = json.loads((meeting_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError("Meeting is not complete yet")

    source_ndjson = meeting_dir / "transcript.ndjson"
    entries = [
        json.loads(line)
        for line in source_ndjson.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not entries:
        raise ValueError("Meeting transcript is empty")

    embeddings: List[Optional[np.ndarray]] = [None] * len(entries)
    sys_wav = meeting_dir / "system.wav"
    mic_wav = meeting_dir / "microphone.wav"
    need_sys = sys_wav.exists() and any(e.get("source") == "system" for e in entries)
    need_mic = cluster_mic and mic_wav.exists() and any(e.get("source") == "microphone" for e in entries)

    if need_sys or need_mic:
        active_embedder = embedder or SpeakerEmbedder()
        if need_sys:
            audio, sr = load_wav_f32(sys_wav)
            for idx, entry in enumerate(entries):
                if entry.get("source") == "system":
                    embeddings[idx] = active_embedder.embed_window(
                        audio, int(entry["start_ms"]), int(entry["end_ms"]), sample_rate=sr
                    )
        if need_mic:
            mic_audio, mic_sr = load_wav_f32(mic_wav)
            for idx, entry in enumerate(entries):
                if entry.get("source") == "microphone":
                    embeddings[idx] = active_embedder.embed_window(
                        mic_audio, int(entry["start_ms"]), int(entry["end_ms"]), sample_rate=mic_sr
                    )

    assignments, voice_clusters = cluster_utterance_embeddings(
        entries,
        embeddings,
        similarity_threshold=similarity_threshold,
        max_speakers=max_speakers,
        target_source="system",
    )

    if cluster_mic:
        mic_assignments, mic_clusters = cluster_utterance_embeddings(
            entries,
            embeddings,
            similarity_threshold=similarity_threshold,
            max_speakers=max_speakers,
            target_source="microphone",
            start_index=len(voice_clusters) + 1,
        )
        for idx, cid in enumerate(mic_assignments):
            if cid is not None:
                assignments[idx] = cid
        voice_clusters.update(mic_clusters)

    profile_store = VoiceProfileStore(voices_path)
    cluster_map: Dict[str, str] = {}
    for cid, vc in voice_clusters.items():
        matched_name, score = profile_store.match(vc.centroid, min_score=voice_match_threshold)
        if matched_name:
            vc.matched_profile_name = matched_name
            vc.matched_profile_score = score
            cluster_map[cid] = matched_name
        else:
            cluster_map[cid] = cid

    speakers: List[str] = []
    for entry, cid in zip(entries, assignments):
        if entry.get("source") == "microphone" and not cluster_mic:
            speakers.append(self_label)
        elif cid and cid in cluster_map:
            speakers.append(cluster_map[cid])
        else:
            speakers.append(self_label if entry.get("source") == "microphone" else "Them")

    proposals = propose_speaker_names_from_transcript(entries, assignments)

    enriched = []
    for entry, cid, spk in zip(entries, assignments, speakers):
        row = dict(entry)
        row["speaker"] = spk
        if cid:
            row["voice_cluster"] = cid
        enriched.append(row)

    write_text_atomic(
        meeting_dir / "transcript.speakers.ndjson",
        "\n".join(json.dumps(r, ensure_ascii=False) for r in enriched) + "\n",
    )
    write_text_atomic(
        meeting_dir / "transcript.speakers.md",
        render_speakers_md(manifest, entries, speakers),
    )

    clusters_payload = {
        "version": 1,
        "meeting_id": manifest.get("id"),
        "cluster_mic": cluster_mic,
        "clusters": {
            cid: {
                "source": vc.source,
                "utterances": len(vc.segment_indices),
                "total_duration_ms": vc.total_duration_ms,
                "resolved_speaker": cluster_map.get(cid, cid),
                "matched_profile": vc.matched_profile_name,
                "matched_score": round(vc.matched_profile_score, 4),
                "centroid": [round(float(x), 6) for x in vc.centroid],
            }
            for cid, vc in voice_clusters.items()
        },
    }
    write_text_atomic(
        meeting_dir / "voice_clusters.json",
        json.dumps(clusters_payload, indent=2, ensure_ascii=False) + "\n",
    )
    if proposals:
        write_text_atomic(
            meeting_dir / "speaker_name_proposals.json",
            json.dumps(proposals, indent=2, ensure_ascii=False) + "\n",
        )

    return {
        "meeting_id": manifest.get("id"),
        "meeting_dir": str(meeting_dir),
        "cluster_mic": cluster_mic,
        "cluster_map": cluster_map,
        "name_proposals": proposals,
        "speakers_ndjson": str(meeting_dir / "transcript.speakers.ndjson"),
        "speakers_md": str(meeting_dir / "transcript.speakers.md"),
    }


def apply_names_to_meeting(
    meeting_id_or_path: str,
    name_map: Dict[str, object],
    *,
    meetings_root: Path = DEFAULT_HEX_MEETINGS_DIR,
    voices_path: Path = DEFAULT_VOICES_PATH,
    save_voices: bool = False,
) -> Dict[str, str]:
    """Apply confirmed cluster->name mappings to a diarized meeting's sidecars (and optionally save voiceprints)."""
    meeting_dir = resolve_meeting_dir(meeting_id_or_path, meetings_root=meetings_root)
    manifest = json.loads((meeting_dir / "manifest.json").read_text(encoding="utf-8"))
    spk_ndjson = meeting_dir / "transcript.speakers.ndjson"
    if not spk_ndjson.exists():
        raise FileNotFoundError("Run `hex-diarizer diarize` first")
    rows = [json.loads(line) for line in spk_ndjson.read_text(encoding="utf-8").splitlines() if line.strip()]
    assignments = [r.get("voice_cluster") for r in rows]
    speakers = [r.get("speaker", "Them") for r in rows]

    updated_speakers, applied = apply_confirmed_name_map(speakers, assignments, name_map)
    if not applied:
        return {}

    for row, spk in zip(rows, updated_speakers):
        row["speaker"] = spk

    write_text_atomic(
        spk_ndjson,
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
    )
    write_text_atomic(
        meeting_dir / "transcript.speakers.md",
        render_speakers_md(manifest, rows, updated_speakers),
    )

    if save_voices and (meeting_dir / "voice_clusters.json").exists():
        clusters_data = json.loads((meeting_dir / "voice_clusters.json").read_text(encoding="utf-8")).get("clusters", {})
        store = VoiceProfileStore(voices_path)
        for cid, name in applied.items():
            info = clusters_data.get(cid)
            if info and info.get("centroid"):
                store.update_profile(
                    name,
                    np.asarray(info["centroid"], dtype=np.float32),
                    int(info.get("total_duration_ms", 0)),
                )
        store.save()

    return applied