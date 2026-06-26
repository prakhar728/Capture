"""Segment publisher — push in-person transcription segments onto the Redis stream Conclave consumes.

P2 of the migration: the in-person path publishes to the SAME `transcription_segments` stream and the
SAME payload shape the online recato-bot uses, so Conclave's existing `connectors/capture/consumer.py`
ingests in-person segments with no change. The only difference from online is the speaker label source
(`local_speaker` from acoustic diarization vs a participant name from the DOM).

Payload (matches the online wire format, capture/README.md "Redis streams"):
    XADD transcription_segments * payload '{"type":"transcription","uid":"<meeting>",
      "segments":[{"start":..,"end":..,"text":"..","speaker":"<local_speaker>","completed":true,
                   "absolute_start_time":"..","absolute_end_time":".."}]}'

Synchronous on purpose: the in-person orchestrator runs in a threadpool (its ASR call blocks), so a sync
XADD there is correct and avoids cross-event-loop client reuse. `Publisher` is a Protocol so the
orchestrator is unit-testable with `InMemoryPublisher`; `RedisPublisher` is a thin XADD.
"""
from __future__ import annotations

import json
from typing import Protocol

from diarization import config


class Publisher(Protocol):
    def publish_transcription(self, uid: str, segments: list[dict]) -> None: ...


class InMemoryPublisher:
    """Test double: records every published batch instead of hitting Redis."""

    def __init__(self):
        self.published: list[dict] = []

    def publish_transcription(self, uid: str, segments: list[dict]) -> None:
        self.published.append({"type": "transcription", "uid": uid, "segments": segments})


class RedisPublisher:
    """XADD the online-shaped payload onto `config.SEGMENT_STREAM` (lazy sync redis client)."""

    def __init__(self, url: str | None = None, stream: str | None = None):
        self._url = url or config.REDIS_URL
        self._stream = stream or config.SEGMENT_STREAM
        self._client = None

    def _redis(self):
        if self._client is None:
            import redis  # lazy: keep redis out of the torch-free import path

            self._client = redis.from_url(self._url, decode_responses=True)
        return self._client

    def publish_transcription(self, uid: str, segments: list[dict]) -> None:
        payload = json.dumps({"type": "transcription", "uid": uid, "segments": segments})
        self._redis().xadd(self._stream, {"payload": payload})

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
