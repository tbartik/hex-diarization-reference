"""CLI for hex-diarization-reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .audio_diarizer import DEFAULT_VOICES_PATH, VoiceProfileStore
from .name_suggester import propose_speaker_names_from_transcript
from .pipeline import apply_names_to_meeting, diarize_meeting, resolve_meeting_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hex-diarizer",
        description="Local post-recording speaker diarization reference prototype for Hex meetings.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_diar = sub.add_parser("diarize", help="Diarize a completed Hex meeting directory")
    p_diar.add_argument("meeting", nargs="?", default="latest", help="Meeting path, ID, prefix, or 'latest'")
    p_diar.add_argument("--cluster-mic", action="store_true", help="Also cluster microphone.wav (in-room meetings)")
    p_diar.add_argument("--threshold", type=float, default=0.56, help="Clustering cosine similarity threshold")
    p_diar.add_argument("--voice-threshold", type=float, default=0.62, help="Saved voiceprint match threshold")
    p_diar.add_argument("--max-speakers", type=int, default=10, help="Maximum clusters per track")
    p_diar.add_argument("--self-label", default="You", help="Label for unclustered microphone turns")
    p_diar.add_argument("--voices-file", type=Path, default=DEFAULT_VOICES_PATH)
    p_diar.add_argument("--json", action="store_true", help="Print JSON summary")

    p_prop = sub.add_parser("propose-names", help="Show transcript-based speaker name proposals (unconfirmed)")
    p_prop.add_argument("meeting", nargs="?", default="latest")

    p_apply = sub.add_parser("apply-names", help="Apply confirmed mappings from speaker_name_proposals.json")
    p_apply.add_argument("meeting", nargs="?", default="latest")
    p_apply.add_argument("--file", type=Path, default=None, help="Path to proposals or {cluster: name} JSON file")
    p_apply.add_argument("--save-voices", action="store_true", help="Also save confirmed clusters to voices.json")
    p_apply.add_argument("--voices-file", type=Path, default=DEFAULT_VOICES_PATH)

    p_voices = sub.add_parser("voices", help="Manage persistent speaker voiceprint profiles")
    vsub = p_voices.add_subparsers(dest="vcmd", required=True)

    v_list = vsub.add_parser("list", help="List saved voice profiles")
    v_list.add_argument("--voices-file", type=Path, default=DEFAULT_VOICES_PATH)

    v_label = vsub.add_parser("label", help="Name a cluster from a diarized meeting and save its voiceprint")
    v_label.add_argument("meeting", help="Meeting path, ID, prefix, or 'latest'")
    v_label.add_argument("cluster_id", help="Cluster ID such as SPEAKER_01")
    v_label.add_argument("name", help="Display name to associate with this voice")
    v_label.add_argument("--voices-file", type=Path, default=DEFAULT_VOICES_PATH)

    v_rename = vsub.add_parser("rename", help="Rename a saved voice profile")
    v_rename.add_argument("old_name")
    v_rename.add_argument("new_name")
    v_rename.add_argument("--voices-file", type=Path, default=DEFAULT_VOICES_PATH)

    v_del = vsub.add_parser("delete", help="Delete a saved voice profile")
    v_del.add_argument("name")
    v_del.add_argument("--voices-file", type=Path, default=DEFAULT_VOICES_PATH)

    args = parser.parse_args(argv)

    if args.cmd == "diarize":
        res = diarize_meeting(
            args.meeting,
            voices_path=args.voices_file,
            similarity_threshold=args.threshold,
            voice_match_threshold=args.voice_threshold,
            max_speakers=args.max_speakers,
            cluster_mic=args.cluster_mic,
            self_label=args.self_label,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "propose-names":
        mdir = resolve_meeting_dir(args.meeting)
        rows = [
            json.loads(line)
            for line in (mdir / "transcript.speakers.ndjson").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        proposals = propose_speaker_names_from_transcript(rows, [r.get("voice_cluster") for r in rows])
        print(json.dumps(proposals, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "apply-names":
        mdir = resolve_meeting_dir(args.meeting)
        map_path = args.file or (mdir / "speaker_name_proposals.json")
        name_map = json.loads(map_path.read_text(encoding="utf-8"))
        applied = apply_names_to_meeting(
            str(mdir),
            name_map,
            voices_path=args.voices_file,
            save_voices=args.save_voices,
        )
        print(json.dumps({"applied": applied}, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "voices":
        if args.vcmd == "list":
            store = VoiceProfileStore(args.voices_file)
            out = {
                name: {
                    "total_duration_sec": round(info.get("total_duration_ms", 0) / 1000.0, 1),
                    "embedding_dim": len(info.get("embedding", [])),
                }
                for name, info in store.profiles.items()
            }
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return 0
        if args.vcmd == "label":
            applied = apply_names_to_meeting(
                args.meeting,
                {args.cluster_id: args.name},
                voices_path=args.voices_file,
                save_voices=True,
            )
            print(json.dumps({"labeled": applied}, indent=2, ensure_ascii=False))
            return 0
        if args.vcmd == "rename":
            store = VoiceProfileStore(args.voices_file)
            store.rename_profile(args.old_name, args.new_name)
            store.save()
            print(json.dumps({"renamed": [args.old_name, args.new_name]}))
            return 0
        if args.vcmd == "delete":
            store = VoiceProfileStore(args.voices_file)
            removed = store.delete_profile(args.name)
            store.save()
            print(json.dumps({"deleted": args.name, "existed": removed}))
            return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())