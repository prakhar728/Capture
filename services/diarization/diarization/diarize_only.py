"""The diarization/identity seam — capture's half, with identity sliced off.

In the donor (FPM/VFTE), `fpm/diarize/postpass.py` ran a fused diarize→identify pass: it wrapped the
diarizer in a `SessionIdentifier` that re-embedded every segment against the persistent voiceprint
store and emitted the 7-field C2 shape `{start, end, local_speaker, voiceprint_id, name, decision,
confidence}`. This module is what that pass becomes once diarization moves to capture: it drives the
**diarizer alone** and emits the **left half only** — `{start, end, local_speaker}`.

There is no `SessionIdentifier` here, no store, no embedder-for-identity, and no voiceprint_id/name.
That is the whole point of the migration: capture answers *"who (locally) spoke when"*; VFTE answers
*"which known person is local_speaker N"* downstream (Conclave sends `local_speaker` → VFTE in P4).

`local_speaker` is an engine-local cluster label (e.g. "speaker0", or a stitched "g0" from the DiariZen
windowed linker) — STABLE within a session, never a `voiceprint_id`, never stable across sessions.
"""
from __future__ import annotations

from collections.abc import Iterator

from diarization import config
from diarization.base import Segment

_FEED_SEC = 0.5  # chunk size the diarizer is fed at


def segment_dict(s: Segment) -> dict:
    """Serialize a Segment to capture's wire shape — no identity. `text` is included ONLY when the
    engine attached it (post-pass engines that also transcribe, e.g. Deepgram batch); separation-only
    engines omit it, so the on-the-wire shape stays the same three fields for diart/DiariZen."""
    d = {
        "start": round(s.start, 3),
        "end": round(s.end, 3),
        "local_speaker": s.local_speaker,
    }
    if s.text is not None:
        d["text"] = s.text
    return d


def iter_diarize(audio, workspace, *, diarizer, sample_rate=None) -> Iterator[dict]:
    """Diarize `audio` with `diarizer` → `{start,end,local_speaker}` dicts, then a final transcript.

    Transport-agnostic, batch-shaped: feed the clip in `_FEED_SEC` steps (incremental engines like
    diart emit as they go; batch engines like DiariZen emit everything at finish()), then yield a
    final `{"type":"transcript","segments":[...]}`. No identity is computed or attached.
    """
    sr = sample_rate or config.TARGET_SAMPLE_RATE
    step = int(_FEED_SEC * sr)
    diarizer.start(workspace)
    collected: list[Segment] = []
    for i in range(0, len(audio), step):
        for seg in diarizer.feed(audio[i:i + step], sr):
            collected.append(seg)
            yield segment_dict(seg)
    for seg in diarizer.finish():
        collected.append(seg)
        yield segment_dict(seg)
    collected.sort(key=lambda s: (s.start, s.local_speaker))
    yield {"type": "transcript", "segments": [segment_dict(s) for s in collected]}


def run_diarize(audio, workspace, *, diarizer, sample_rate=None) -> dict:
    """Drain `iter_diarize` and return the final `{"type":"transcript","segments":[...]}` dict."""
    transcript = {"type": "transcript", "segments": []}
    for item in iter_diarize(audio, workspace, diarizer=diarizer, sample_rate=sample_rate):
        if isinstance(item, dict) and item.get("type") == "transcript":
            transcript = item
    return transcript
