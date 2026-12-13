"""Separate, confirmable transcript-based speaker name suggestion pass.

Scans a finished diarized transcript (entries with anonymous SPEAKER_XX assignments)
for clear self-introductions and direct-address handoffs in English and German.
Proposals are never auto-applied: uncertain clusters stay anonymous until confirmed.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

# Common non-name words that often follow "I'm ...", "ich bin ...", "this is ...", etc.
_STOPWORDS = {
    # English
    "a", "an", "the", "just", "not", "here", "there", "fine", "good", "great",
    "sorry", "going", "sure", "back", "ready", "done", "happy", "glad", "also",
    "still", "very", "really", "actually", "currently", "working", "calling",
    "joining", "talking", "looking", "trying", "speaking", "listening", "muted",
    "unmuted", "sharing", "recording", "running", "using", "having", "getting",
    "making", "taking", "coming", "leaving", "waiting", "thinking", "wondering",
    "checking", "testing", "from", "with", "on", "in", "at", "to", "for", "of",
    "you", "we", "they", "he", "she", "it", "this", "that", "one", "all", "everyone",
    "everybody", "folks", "team", "guys", "welcome", "thanks", "thank", "please",
    "okay", "ok", "yes", "no", "yeah", "yep", "nope", "well", "right", "now",
    # German
    "ich", "du", "er", "sie", "es", "wir", "ihr", "hier", "dort", "da", "auch",
    "noch", "schon", "mal", "kurz", "gerade", "leider", "wieder", "jetzt", "dann",
    "heute", "morgen", "gestern", "sehr", "ganz", "nur", "nicht", "kein", "keine",
    "gut", "fertig", "bereit", "dabei", "zurück", "stumm", "laut", "danke", "bitte",
    "hallo", "hi", "hey", "moin", "servus", "willkommen", "zusammen", "alle",
    "team", "leute", "ein", "eine", "der", "die", "das", "vom", "aus", "mit", "bei",
}

_NAME_TOKEN = r"[A-ZÄÖÜ][a-zäöüß]{1,20}(?:-[A-ZÄÖÜ][a-zäöüß]{1,20})?"
_FULL_NAME = rf"({_NAME_TOKEN}(?:\s+{_NAME_TOKEN})?)"

_SELF_INTRO_PATTERNS = [
    # English
    re.compile(rf"\b(?:my\s+name\s+is|i\s+am|i['’]m)\s+{_FULL_NAME}\b"),
    re.compile(rf"\b(?:hi|hello|hey),?\s+(?:this\s+is|it['’]s)\s+{_FULL_NAME}\b", re.IGNORECASE),
    re.compile(rf"\b{_FULL_NAME}\s+(?:speaking|here)\b"),
    # German
    re.compile(rf"\b(?:mein\s+name\s+ist|ich\s+heiße|ich\s+heisse|ich\s+bin)\s+{_FULL_NAME}\b", re.IGNORECASE),
    re.compile(rf"\b(?:hallo|hi|hey|moin|servus),?\s+(?:hier\s+ist)\s+{_FULL_NAME}\b", re.IGNORECASE),
]

_DIRECT_ADDRESS_PATTERNS = [
    # English: "Thanks, Anna" / "Over to you, Anna" / "Anna, what do you think?"
    re.compile(rf"\b(?:thanks|thank\s+you|over\s+to\s+you|go\s+ahead),?\s+{_FULL_NAME}\b", re.IGNORECASE),
    # German: "Danke, Anna" / "Bitte, Anna" / "Weiter mit Anna"
    re.compile(rf"\b(?:danke|vielen\s+dank|bitte\s+schön|weiter\s+mit),?\s+{_FULL_NAME}\b", re.IGNORECASE),
]


def _clean_candidate(raw: str) -> Optional[str]:
    parts = raw.strip().split()
    if not parts or len(parts) > 2:
        return None
    # Require capitalized first token to avoid matching common lowercase phrases when IGNORECASE is used
    if not parts[0][0].isupper():
        return None
    kept: List[str] = []
    for i, part in enumerate(parts):
        if part.casefold() in _STOPWORDS:
            if i == 0:
                return None
            break
        if not part[0].isupper():
            break
        kept.append(part)
    if not kept:
        return None
    return " ".join(kept)


def propose_speaker_names_from_transcript(
    entries: List[dict],
    assignments: List[Optional[str]],
    max_handoff_gap_ms: int = 4000,
) -> Dict[str, dict]:
    """
    Scan a diarized transcript for unambiguous speaker name clues.

    Returns a dictionary keyed by cluster ID (e.g. "SPEAKER_01") with:
      - proposed_name: str
      - confidence: "high" | "medium"
      - confirmed: False (caller / user must explicitly confirm before applying)
      - evidence: list of {index, start_ms, kind, quote}

    Clusters with conflicting or insufficient evidence are omitted (left anonymous).
    """
    # Collect evidence per cluster: cluster_id -> name -> list of evidence dicts
    candidates: Dict[str, Dict[str, List[dict]]] = {}

    for idx, (entry, cid) in enumerate(zip(entries, assignments)):
        text = str(entry.get("text", "")).strip()
        if not text:
            continue

        # 1. Self-introductions apply directly to the current speaker's cluster
        if cid:
            for pattern in _SELF_INTRO_PATTERNS:
                for match in pattern.finditer(text):
                    name = _clean_candidate(match.group(1))
                    if name:
                        candidates.setdefault(cid, {}).setdefault(name, []).append(
                            {
                                "index": idx,
                                "start_ms": int(entry.get("start_ms", 0)),
                                "kind": "self_intro",
                                "quote": text[:160],
                            }
                        )

        # 2. Direct address ("Thanks, Anna" / "Over to you, Lukas") points to the adjacent speaker
        for pattern in _DIRECT_ADDRESS_PATTERNS:
            for match in pattern.finditer(text):
                name = _clean_candidate(match.group(1))
                if not name:
                    continue
                target_cid: Optional[str] = None
                lower_match = match.group(0).casefold()
                is_thanks = lower_match.startswith(("thanks", "thank you", "danke", "vielen dank"))

                # "Thanks, Anna" usually refers to the speaker who just finished (idx - 1);
                # "Over to you, Anna" / "Go ahead, Anna" refers to the next speaker (idx + 1).
                neighbor_order = (idx - 1, idx + 1) if is_thanks else (idx + 1, idx - 1)
                for n_idx in neighbor_order:
                    if not (0 <= n_idx < len(entries)):
                        continue
                    n_cid = assignments[n_idx]
                    if not n_cid or n_cid == cid:
                        continue
                    gap = (
                        int(entry["start_ms"]) - int(entries[n_idx]["end_ms"])
                        if n_idx < idx
                        else int(entries[n_idx]["start_ms"]) - int(entry["end_ms"])
                    )
                    if -1000 <= gap <= max_handoff_gap_ms:
                        target_cid = n_cid
                        break

                if target_cid:
                    candidates.setdefault(target_cid, {}).setdefault(name, []).append(
                        {
                            "index": idx,
                            "start_ms": int(entry.get("start_ms", 0)),
                            "kind": "direct_address",
                            "quote": text[:160],
                        }
                    )

    proposals: Dict[str, dict] = {}
    used_names: Dict[str, str] = {}

    for cid, name_ev in sorted(candidates.items()):
        # Skip if conflicting distinct names were detected for the same cluster
        if len(name_ev) != 1:
            continue
        name, ev_list = next(iter(name_ev.items()))
        has_self_intro = any(e["kind"] == "self_intro" for e in ev_list)
        if not has_self_intro and len(ev_list) < 1:
            continue
        confidence = "high" if has_self_intro else "medium"
        proposals[cid] = {
            "proposed_name": name,
            "confidence": confidence,
            "confirmed": False,
            "evidence": ev_list,
        }
        key = name.casefold()
        if key in used_names:
            # Same name proposed for two different clusters -> ambiguous, drop both
            other_cid = used_names[key]
            proposals.pop(cid, None)
            proposals.pop(other_cid, None)
        else:
            used_names[key] = cid

    return proposals


def apply_confirmed_name_map(
    speakers: List[str],
    assignments: List[Optional[str]],
    name_map: Dict[str, object],
) -> Tuple[List[str], Dict[str, str]]:
    """
    Apply ONLY explicitly confirmed cluster->name mappings.

    `name_map` accepts either:
      - a proposal dict: {"SPEAKER_01": {"proposed_name": "Anna", "confirmed": True, ...}}
      - a plain confirmed dict: {"SPEAKER_01": "Anna"}

    Unconfirmed or omitted clusters remain untouched.
    """
    confirmed: Dict[str, str] = {}
    for cid, value in name_map.items():
        if isinstance(value, str) and value.strip():
            confirmed[cid] = value.strip()
        elif isinstance(value, dict) and value.get("confirmed") is True:
            proposed = value.get("proposed_name")
            if isinstance(proposed, str) and proposed.strip():
                confirmed[cid] = proposed.strip()

    updated = [
        confirmed[cid] if (cid and cid in confirmed) else spk
        for spk, cid in zip(speakers, assignments)
    ]
    return updated, confirmed