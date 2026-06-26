"""Centroid math for the ephemeral cross-window speaker *linker* — NOT identity, NOT a store.

The DiariZen windowed path stitches each window's arbitrary speaker labels into stable global ids
(g0, g1, …) by embedding a speaker's window-audio with CAM++ and matching it against a running bank
of in-memory centroids (see `diarizen_engine._EphemeralSpeakerLinker`). That stitch reuses two pieces
of pure-numpy math that, in the donor (FPM/VFTE), also back identity:

  - `classify` (donor `fpm/match.py`): calibrated-cosine open-set decision.
  - `Voiceprint` centroid maintenance (donor `fpm/store/models.py`): exemplar retention + L2 centroid.

This module is the **linker-only subset** of that math. Per the migration's R4 (two CAM++ roles travel
separately): the *linker* lives in capture; *identity matching against the persistent voiceprint store*
stays in VFTE. So we copy the centroid math (same model, stitching job) and deliberately DROP everything
store/consent/identity: no DB, no owner_email/consent flags, no quality/drift, no persistence. Nothing
here reads or writes any store — it stitches one meeting's windows together and is thrown away.

Adapted from VoxTerm `audio/speakers/models.py` + `audio/.../match` (MIT).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from diarization.config import (
    AMBIGUOUS_MARGIN,
    MATCH_ACCEPT,
    MATCH_REJECT,
    SCORE_ALPHA,
    SCORE_BETA,
)

MAX_EXEMPLARS = 20
MULTI_CENTROID_MIN = 15  # min exemplars before sub-centroids kick in
MULTI_CENTROID_K = 3


# ── open-set match (linker stitch decision) ─────────────────────────


@dataclass
class MatchResult:
    decision: str                 # MATCH | AMBIGUOUS | UNKNOWN | LOW
    voiceprint_id: str | None     # the matched global id (set only on MATCH)
    score: float                  # raw cosine to the best centroid
    confidence: float             # sigmoid-calibrated [0, 1]


def calibrate(cos: float) -> float:
    return 1.0 / (1.0 + math.exp(-(SCORE_ALPHA * cos + SCORE_BETA)))


def classify(query: np.ndarray, centroids: dict[str, np.ndarray]) -> MatchResult:
    """Classify a query embedding against a bank of centroids (id → centroid)."""
    q = np.asarray(query, dtype=np.float32)
    n = float(np.linalg.norm(q))
    if n > 1e-10:
        q = q / n
    scored = sorted(
        ((vid, float(q @ np.asarray(c, dtype=np.float32))) for vid, c in centroids.items()),
        key=lambda kv: kv[1],
        reverse=True,
    )
    if not scored:
        return MatchResult("UNKNOWN", None, -1.0, 0.0)

    best_vid, best = scored[0]
    second = scored[1][1] if len(scored) > 1 else -1.0
    conf = calibrate(best)

    if best < MATCH_REJECT:
        return MatchResult("UNKNOWN", None, best, conf)
    if best < second + AMBIGUOUS_MARGIN:
        return MatchResult("AMBIGUOUS", None, best, conf)
    if best >= MATCH_ACCEPT:
        return MatchResult("MATCH", best_vid, best, conf)
    return MatchResult("LOW", None, best, conf)


# ── ephemeral centroid (a global linker cluster, in-memory only) ────


@dataclass
class Voiceprint:
    """One linker cluster's running centroid. A misnomer kept for math-parity with the donor — it is
    NOT a stored voiceprint: it holds no consent, no owner, no DB row, and never leaves the process.

    The linker constructs these as `Voiceprint(gid, "_link_", name="")` and only ever touches
    `.centroid`, `.add_exemplar`, `.recompute_centroid`. The full centroid machinery (redundancy-aware
    retention, L2-normalized centroid, k-means sub-centroids for mature clusters) is kept byte-identical
    to the donor so stitching behavior matches the validated engine exactly.
    """

    voiceprint_id: str
    workspace_id: str
    name: str = ""

    centroid: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    exemplars: list[np.ndarray] = field(default_factory=list)
    sub_centroids: list[np.ndarray] = field(default_factory=list)

    def add_exemplar(self, embedding: np.ndarray) -> None:
        """Add an exemplar; if full, replace the one most redundant with the centroid."""
        emb = embedding.astype(np.float32)
        if len(self.exemplars) < MAX_EXEMPLARS:
            self.exemplars.append(emb.copy())
        elif self.centroid.size:
            sims = [float(self.centroid @ e) for e in self.exemplars]  # unit vectors → cos
            self.exemplars[int(np.argmax(sims))] = emb.copy()

    def recompute_centroid(self) -> None:
        """Centroid = L2-normalized mean of exemplars; refresh sub-centroids."""
        if not self.exemplars:
            return
        mean = np.stack(self.exemplars).mean(axis=0)
        norm = float(np.linalg.norm(mean))
        self.centroid = (mean / norm if norm > 1e-10 else mean).astype(np.float32)
        if len(self.exemplars) >= MULTI_CENTROID_MIN:
            self._compute_sub_centroids()
        else:
            self.sub_centroids = []

    def _compute_sub_centroids(self) -> None:
        k = min(MULTI_CENTROID_K, len(self.exemplars) // 3)
        if k < 2:
            self.sub_centroids = []
            return
        data = np.stack(self.exemplars)
        centers = data[np.linspace(0, len(data) - 1, k, dtype=int)].copy()
        for _ in range(10):
            assign = (data @ centers.T).argmax(axis=1)
            new = np.zeros_like(centers)
            for ci in range(k):
                mask = assign == ci
                if mask.any():
                    m = data[mask].mean(axis=0)
                    nm = float(np.linalg.norm(m))
                    new[ci] = m / nm if nm > 1e-10 else m
                else:
                    new[ci] = centers[ci]
            if np.allclose(centers, new, atol=1e-6):
                break
            centers = new
        self.sub_centroids = [c.astype(np.float32) for c in centers]

    def best_match_score(self, embedding: np.ndarray) -> float:
        """Cosine to the nearest sub-centroid (mature cluster) or the centroid."""
        emb = embedding.astype(np.float32)
        if self.sub_centroids:
            return max(float(emb @ c) for c in self.sub_centroids)
        return float(emb @ self.centroid) if self.centroid.size else -1.0
