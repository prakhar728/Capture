# In-person capture — end-state design (P2–P5)

Locked design for the single-mixed-mic in-person path, decided 2026-06-26. One person opens one mic,
records the whole room; capture diarizes that single mixed stream acoustically. This doc is the contract
all four phases agree on; see `../../DIARIZATION-MIGRATION.md` for the migration framing.

## Principle: in-person mirrors online
The online path (recato-bot) already emits **speaker-attributed** transcription segments to Redis
`transcription_segments`, which Conclave's `connectors/capture/consumer.py` ingests. The in-person path
does the **same shape** so Conclave's consumer is reused unchanged — the only difference is the source of
the speaker label: online = participant name (DOM); in-person = `local_speaker` (acoustic diarization
cluster). Identity (local_speaker → real person) resolves post-meeting via VFTE, exactly as online does.

## End-state data flow
```
Browser (1 mic) ──int16 PCM 16kHz over WS──▶ capture in-person session  (P2 ingress)
   capture:
     • diart live diarization ─────────────▶ {start,end,local_speaker} spans          (P1, done)
     • per finalized span: slice its audio → NEAR Whisper ASR → text                   (P3)
     • publish speaker-attributed segment to Redis `transcription_segments`
         {type:"transcription", uid, segments:[{start,end,text, speaker:<local_speaker>, completed}]}
     • buffer the full recording; upload it to Conclave /audio-chunk                   (P2)
   meeting-end:
     • fire DiariZen post-pass handoff (authoritative re-diarization)                  (P1 handoff)

Conclave:                                                                              (P4)
   • existing consumer ingests `transcription_segments` → live_segments  (NO change)
   • at finalize: POST recording + diarization spans → VFTE /v1/identify-spans
        → voiceprint_id/name per local_speaker → resolved_speakers → persist + KB
   • host tags a speaker → VFTE /v1/propose  (unchanged)
   • merge_by_timestamp STAYS in Conclave (used by any residual batch path; not moved)

VFTE / FPM:                                                                            (P5)
   • ADD POST /v1/identify-spans: audio + [{start,end,local_speaker}] → identity per span
       (the "identify half" of SessionIdentifier, NO diarizer)
   • REMOVE diarizer engines + /v1/diarize fused path + factory + diarize config/reqs/tests
   • KEEP store / match / enroll / embed / propose / consent / single-clip identify
```

## Wire contracts
- **Browser → capture:** WS `/v1/inperson/stream?uid=<meeting>&workspace=<ws>&token=<bearer>`; binary int16
  PCM mono 16 kHz frames (~0.5 s); empty binary frame = meeting-end. (Same frame format as the donor live
  contract; browsers pass the token as a query param.)
- **capture → Redis (`transcription_segments`):** the existing online shape, `speaker = local_speaker`.
- **capture → Conclave:** the buffered recording uploaded to `CONCLAVE_AUDIO_CHUNK_URL` (so Conclave owns
  the audio for storage + the identify embed).
- **Conclave → VFTE (`POST /v1/identify-spans`):** multipart `{file=<recording>, workspace, spans=JSON
  [{start,end,local_speaker}]}` → NDJSON `{start,end,local_speaker,voiceprint_id,name,decision,confidence}`
  per span + final `{type:"transcript",segments:[...]}`. This is the exact inverse of today's fused
  `/v1/diarize`: capture diarized, VFTE only identifies.

## Boundary (unchanged from the migration doc)
capture = transcription + diarization (incl. the CAM++ linker). VFTE = identity only (embed→match→tag,
incl. the new identify-spans). Conclave = orchestration + persistence + merge + KB. No layer crosses.

## Open points flagged for review
1. **Post-pass reconciliation.** The live diart attribution is published immediately; the authoritative
   DiariZen post-pass (meeting-end) may relabel speakers. Who applies the correction — capture republishes
   a `diarization_segments` final, or Conclave re-maps at finalize? Current build: capture fires the
   handoff; Conclave reconciliation is left as a P4 follow-up (marked for human test).
2. **ASR chunking granularity.** Current build ASRs one diarized span at a time (clean single-speaker
   audio, speaker-for-free). Alternative: fixed-interval VAD chunks merged in Conclave. Chose per-span for
   consistency with the online per-speaker-stream model.
