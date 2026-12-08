"""Tests for the Cohere Transcribe backend with the Nano model."""

import unicodedata

import pytest

from . import _DIR, _LOCAL_DIR

# Only transformers' main branch has the model (the cohere extra).
pytest.importorskip("transformers.models.cohere_asr_v2")

from wyoming_faster_whisper.cohere_handler import CohereTranscriber  # noqa: E402
from wyoming_faster_whisper.const import COHERE_MODEL  # noqa: E402


def _normalize(text: str) -> str:
    text = "".join(c for c in text if not unicodedata.category(c).startswith("P"))
    return text.replace(" ", "").strip().lower()


@pytest.fixture(scope="module")
def transcriber() -> CohereTranscriber:
    return CohereTranscriber(COHERE_MODEL, cache_dir=_LOCAL_DIR, cpu_threads=4)


@pytest.mark.parametrize(
    ("language", "suffix", "expected"),
    [
        ("en", "en", "Turn on the living room light."),
        ("en-US", "en", "Turn on the living room light."),
        ("de", "de", "Schalte das Wohnzimmerlicht ein."),
        ("es", "es", "Enciende la luz del salón."),
        ("ja", "ja", "リビングの電気をつけて。"),
        ("zh-CN", "zh", "打开客厅的灯"),
        # The model detects the language.
        (None, "de", "Schalte das Wohnzimmerlicht ein."),
    ],
)
def test_cohere_transcribes(
    transcriber: CohereTranscriber, language, suffix: str, expected: str
) -> None:
    wav_path = _DIR / f"living_room_light_{suffix}.wav"
    text = transcriber.transcribe(wav_path, language=language)
    assert _normalize(text) == _normalize(expected)
