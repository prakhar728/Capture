"""ASR client helpers — payload parsing + WAV encoding (no network)."""
import numpy as np

from diarization.asr import _text_from_payload, _wav_bytes


def test_text_from_verbose_json_segments():
    payload = {"segments": [{"text": " Hello"}, {"text": "world "}]}
    assert _text_from_payload(payload) == "Hello world"


def test_text_from_top_level_text():
    assert _text_from_payload({"text": "  just text "}) == "just text"


def test_text_from_empty_payload():
    assert _text_from_payload({}) == ""
    assert _text_from_payload({"segments": []}) == ""


def test_wav_bytes_is_a_valid_wav():
    blob = _wav_bytes(np.zeros(16000, dtype=np.float32), 16000)
    assert blob[:4] == b"RIFF" and blob[8:12] == b"WAVE"
