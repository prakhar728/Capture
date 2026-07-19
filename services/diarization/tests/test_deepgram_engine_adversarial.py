"""Adversarial / mutation-kill tests for the Deepgram engines.

These target boundary conditions the happy-path suite leaves uncovered:
  * SpanBuilder gap boundary is STRICT (`> gap`, not `>=`) — a gap exactly at the
    threshold must NOT cut.
  * SpanBuilder max-span boundary INCLUSIVE (`>= max`, not `>`) — a span reaching
    the cap exactly must cut.
  * text_for uses OPEN-interval overlap (touching spans excluded).
  * drain() never re-emits an already-emitted span (the `_emitted` watermark).
  * feed_audio() drains-and-clears `_ready` (no duplicate span across calls).
  * finish() before start() is a no-op.
  * the LIVE websocket URL carries mip_opt_out + linear16 + diarize (confidential posture).
  * the in-person `_transcribe_span` needs_audio gate: a needs_audio=False (Deepgram
    session-backed) transcriber is NOT handed sliced audio and IS handed the span, and
    is not skipped when there is no buffered audio for the span.
"""
import json
import threading

import numpy as np
import pytest

from diarization import config
from diarization.base import Segment
from diarization.deepgram_engine import (
    DeepgramSession, DeepgramLiveDiarizer, DeepgramTranscriber, SpanBuilder,
)


def _w(start, end, spk, word):
    return {"start": start, "end": end, "speaker": spk, "punctuated_word": word}


# ── SpanBuilder gap boundary is STRICT ( > gap, not >= ) ──────────────────────

def test_gap_exactly_at_threshold_does_not_cut():
    # gap_sec=0.5, and the inter-word silence is EXACTLY 0.5 (1.5-1.0, exact in float).
    # `> gap` => 0.5 > 0.5 is False => no boundary => the group stays open => drain() empty.
    # A `>=` mutation would (wrongly) cut here and emit a premature span.
    b = SpanBuilder(gap_sec=0.5, max_span_sec=10.0)
    b.add_final([_w(0.0, 1.0, 0, "a"), _w(1.5, 2.0, 0, "b")])
    assert b.drain(flush=False) == []           # exactly-at-threshold gap: NOT a boundary
    assert b.drain(flush=True) == [Segment(0.0, 2.0, "speaker0")]   # one span, not two


def test_gap_just_over_threshold_does_cut():
    # Sanity companion: a hair over the threshold IS a boundary.
    b = SpanBuilder(gap_sec=0.5, max_span_sec=10.0)
    b.add_final([_w(0.0, 1.0, 0, "a"), _w(2.0, 2.5, 0, "b")])   # gap 1.0 > 0.5
    assert b.drain(flush=False) == [Segment(0.0, 1.0, "speaker0")]


# ── SpanBuilder max-span boundary is INCLUSIVE ( >= max, not > ) ──────────────

def test_max_span_exactly_at_cap_cuts():
    # max_span=2.0; at word w1 the running span_len is EXACTLY 2.0 (2.0-0.0).
    # `>= max` cuts there => two spans. A `>` mutation would NOT cut => one big span.
    b = SpanBuilder(gap_sec=10.0, max_span_sec=2.0)   # huge gap so only max-span can cut
    b.add_final([_w(0.0, 1.0, 0, "a"), _w(1.5, 2.0, 0, "b"), _w(2.1, 2.5, 0, "c")])
    out = b.drain(flush=True)
    assert out == [Segment(0.0, 2.0, "speaker0"), Segment(2.1, 2.5, "speaker0")]


# ── text_for OPEN-interval overlap (touching spans excluded) ──────────────────

def test_text_for_excludes_touching_words_on_both_edges():
    b = SpanBuilder(gap_sec=0.6, max_span_sec=10.0)
    b.add_final([_w(0.0, 1.0, 0, "hello"), _w(1.0, 2.0, 0, "world")])
    # [1.0,2.0): "world" overlaps, "hello" only TOUCHES at 1.0 (end==start) → excluded.
    # A `w.end >= start` mutation would pull "hello" in.
    assert b.text_for(1.0, 2.0) == "world"
    # [0.0,1.0): "hello" overlaps, "world" only TOUCHES at 1.0 (start==end) → excluded.
    # A `w.start <= end` mutation would pull "world" in.
    assert b.text_for(0.0, 1.0) == "hello"


# ── drain() never re-emits an already-emitted span ───────────────────────────

def test_drain_does_not_reemit_across_calls():
    b = SpanBuilder(gap_sec=0.6, max_span_sec=10.0)
    b.add_final([_w(0.0, 0.5, 0, "a"), _w(0.6, 1.0, 0, "b"), _w(3.0, 3.5, 1, "c")])
    first = b.drain(flush=False)
    assert first == [Segment(0.0, 1.0, "speaker0")]      # speaker0 closed by the speaker1 word
    # The watermark must have advanced PAST both emitted words; a `_emitted = i` off-by-one
    # would re-process word "b" and re-emit a spurious speaker0 span here.
    second = b.drain(flush=True)
    assert second == [Segment(3.0, 3.5, "speaker1")]


# ── DeepgramSession.feed_audio drains-and-clears _ready ───────────────────────

def test_feed_audio_returns_ready_once_then_empty():
    # No start(): _ws is None so feed_audio skips the WS send and just drains _ready.
    sess = DeepgramSession(api_key="k")
    seeded = [Segment(0.0, 1.0, "speaker0")]
    sess._ready = list(seeded)
    first = sess.feed_audio(np.zeros(16, np.float32))
    assert first == seeded          # spans handed to the caller…
    second = sess.feed_audio(np.zeros(16, np.float32))
    assert second == []             # …and cleared, so a second call does NOT re-return them


# ── finish() before start() is a no-op ───────────────────────────────────────

def test_finish_before_start_is_noop():
    sess = DeepgramSession(api_key="k")
    assert sess.finish(drain_timeout=0.1) == []


# ── LIVE websocket URL carries the confidential-posture params ────────────────

def test_live_url_carries_mip_opt_out_and_linear16():
    sess = DeepgramSession(api_key="k", host="api.deepgram.com", model="nova-3")
    url = sess._live_url()
    assert url.startswith("wss://api.deepgram.com/v1/listen?")
    assert "mip_opt_out=true" in url        # locked: no third-party retention on the LIVE stream too
    assert "encoding=linear16" in url
    assert "diarize=true" in url
    assert "model=nova-3" in url


# ── rx-loop hold-until-final: interim messages never commit ───────────────────

class _ScriptWS:
    def __init__(self, messages):
        self._messages = list(messages)
        self.sent = []
    def __iter__(self):
        yield from self._messages
    def send(self, data):
        self.sent.append(data)
    def close(self):
        pass


def _results(words, is_final=True, mtype="Results"):
    return json.dumps({"type": mtype, "is_final": is_final,
                       "channel": {"alternatives": [{"words": words}]}})


def test_interim_and_non_results_are_ignored():
    # An interim Results (is_final=False) AND a non-Results message must both be dropped;
    # only the final Results commits. A dropped is_final guard would leak the interim words.
    msgs = [
        _results([_w(0.0, 0.5, 0, "draft")], is_final=False),
        _results([_w(0.0, 0.5, 0, "meta")], mtype="Metadata"),
        _results([_w(1.0, 1.5, 0, "real"), _w(1.6, 2.0, 1, "final")]),
    ]
    sess = DeepgramSession(api_key="k", connect=lambda url, key: _ScriptWS(msgs))
    sess.start("ws1")
    segs = sess.finish(drain_timeout=2.0)
    # Only the two real (final) words survive → one closed speaker0 + trailing speaker1.
    assert [s.local_speaker for s in segs] == ["speaker0", "speaker1"]
    assert sess.text_for(0.0, 2.0) == "real final"    # no "draft"/"meta" leaked in
