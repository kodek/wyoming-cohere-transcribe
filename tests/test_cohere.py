"""Tests for the Cohere Transcribe backend with the Nano model."""

import unicodedata
import wave
from pathlib import Path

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


def _write_silence_wav(path: Path, duration_s: float) -> Path:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setframerate(16000)
        wav_file.setsampwidth(2)
        wav_file.setnchannels(1)
        wav_file.writeframes(bytes(int(duration_s * 16000) * 2))
    return path


@pytest.mark.parametrize("duration_s", [0.02, 0.08, 0.20, 3.0])
@pytest.mark.parametrize("language", ["en", None])
def test_cohere_returns_empty_on_silence(
    transcriber: CohereTranscriber,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    duration_s: float,
    language,
) -> None:
    wav_path = _write_silence_wav(tmp_path / f"silence_{duration_s}.wav", duration_s)

    def _fail_generate(*args, **kwargs):
        raise AssertionError("model.generate() should not run on silent audio")

    monkeypatch.setattr(transcriber.model, "generate", _fail_generate)
    assert transcriber.transcribe(wav_path, language=language) == ""


def _write_speech_cut(path: Path, start_s: float, duration_s: float) -> Path:
    with wave.open(str(_DIR / "living_room_light_en.wav"), "rb") as src:
        src.setpos(int(start_s * 16000))
        frames = src.readframes(int(duration_s * 16000))
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setframerate(16000)
        wav_file.setsampwidth(2)
        wav_file.setnchannels(1)
        wav_file.writeframes(frames)
    return path


@pytest.mark.parametrize(("duration_s", "transcribed"), [(0.2, False), (0.3, True)])
def test_cohere_skips_speech_shorter_than_its_resolution(
    transcriber: CohereTranscriber,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    duration_s: float,
    transcribed: bool,
) -> None:
    wav_path = _write_speech_cut(tmp_path / "cut.wav", 0.5, duration_s)
    calls = []
    generate = transcriber.model.generate

    def _count_generate(*args, **kwargs):
        calls.append(1)
        return generate(*args, **kwargs)

    monkeypatch.setattr(transcriber.model, "generate", _count_generate)
    text = transcriber.transcribe(wav_path, language="en")
    assert bool(calls) == transcribed
    if not transcribed:
        assert text == ""
