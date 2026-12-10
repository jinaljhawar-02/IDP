"""Unit tests for Subpart 1 (Audio extraction, Whisper wrapper, and WER normalization)."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.eval_whisper import normalize_for_wer
from src import audio_extractor as ae
from src import subpart1_asr as s1


@pytest.mark.parametrize(
    "valid_url",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ",
        "https://youtube.com/shorts/abc123XYZ",
        "https://m.youtube.com/live/xyz987",
    ],
)
def test_validate_youtube_url_accepts_valid_urls(valid_url: str) -> None:
    assert ae.validate_youtube_url(valid_url) == valid_url


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "not-a-url",
        "ftp://youtube.com/watch?v=123",
        "https://vimeo.com/12345",
        "https://www.youtube.com/watch",
        "https://youtu.be/",
    ],
)
def test_validate_youtube_url_rejects_invalid_urls(bad_url: str) -> None:
    with pytest.raises(ValueError):
        ae.validate_youtube_url(bad_url)


def test_deduplicate_consecutive_segments_caps_hallucination_loops() -> None:
    segments = [
        {"start": 0.0, "end": 1.0, "text": "नमस्ते दोस्तों"},
        {"start": 1.0, "end": 2.0, "text": "धन्यवाद"},
        {"start": 2.0, "end": 3.0, "text": "धन्यवाद"},
        {"start": 3.0, "end": 4.0, "text": "धन्यवाद"},
        {"start": 4.0, "end": 5.0, "text": "धन्यवाद"},
        {"start": 5.0, "end": 6.0, "text": "आज का टॉपिक शुरू करते हैं"},
    ]
    cleaned = s1.deduplicate_consecutive_segments(segments, max_consecutive_repeats=2)
    texts = [seg["text"] for seg in cleaned]
    assert texts == [
        "नमस्ते दोस्तों",
        "धन्यवाद",
        "धन्यवाद",
        "आज का टॉपिक शुरू करते हैं",
    ]


def test_extract_and_transcribe_contract_and_cleanup(tmp_path: Path, monkeypatch) -> None:
    fake_wav = tmp_path / "audio_test.wav"
    fake_wav.write_bytes(b"RIFF0000WAVE")

    def fake_download(url: str, output_dir: Path | str = "downloads") -> ae.AudioExtractionResult:
        return ae.AudioExtractionResult(
            video_id="vid123",
            title="Hindi ML Tutorial",
            duration_sec=10.0,
            audio_path=fake_wav,
        )

    class DummyTranscriber:
        def transcribe_audio_file(self, audio_path: Path | str, language: str = "hi"):
            assert Path(audio_path).exists()
            assert language == "hi"
            return (
                "नमस्ते दोस्तों आज हम सीखेंगे",
                [{"start": 0.0, "end": 3.0, "text": "नमस्ते दोस्तों आज हम सीखेंगे"}],
                10.0,
            )

    monkeypatch.setattr(s1, "download_youtube_audio", fake_download)
    monkeypatch.setattr(s1, "get_transcriber", lambda **kwargs: DummyTranscriber())

    result = s1.extract_and_transcribe(
        "https://www.youtube.com/watch?v=vid123",
        keep_audio=False,
        output_dir=tmp_path,
    )
    assert result["video_id"] == "vid123"
    assert result["title"] == "Hindi ML Tutorial"
    assert result["language"] == "hi"
    assert result["hindi_transcript"] == "नमस्ते दोस्तों आज हम सीखेंगे"
    assert len(result["segments"]) == 1
    assert not fake_wav.exists()


def test_normalize_for_wer_strips_devanagari_and_ascii_punct() -> None:
    raw = "नमस्ते दोस्तों! आज हम (मशीन लर्निंग) सीखेंगे।"
    assert normalize_for_wer(raw) == "नमस्ते दोस्तों आज हम मशीन लर्निंग सीखेंगे"


def test_load_pcm16_wav_as_float32(tmp_path: Path) -> None:
    import array
    import wave

    wav_path = tmp_path / "tone.wav"
    samples = array.array("h", [0, 16384, -16384, 32767])
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(samples.tobytes())

    arr, duration = s1.load_pcm16_wav_as_float32(wav_path)
    assert arr.shape == (4,)
    assert str(arr.dtype) == "float32"
    assert duration == pytest.approx(4 / 16000.0)


def test_normalize_transcript_text_strips_foreign_hallucination_scripts() -> None:
    noisy = "नमस्ते दोस्तों ważा 歠ीट \ufffd machine learning 넘योन Не"
    assert s1.normalize_transcript_text(noisy) == "नमस्ते दोस्तों machine learning"


def test_deduplicate_drops_low_confidence_and_high_compression_segments() -> None:
    segments = [
        {"start": 0.0, "end": 2.0, "text": "आज हम सीखेंगे", "no_speech_prob": 0.1, "avg_logprob": -0.3},
        {"start": 2.0, "end": 4.0, "text": "म्यूजिक शोर", "no_speech_prob": 0.90, "avg_logprob": -1.1},
        {"start": 4.0, "end": 6.0, "text": "बार बार बार", "compression_ratio": 2.6, "avg_logprob": -0.2},
        {"start": 6.0, "end": 8.0, "text": "हिंग्लिश वाक्य", "no_speech_prob": 0.2, "avg_logprob": -1.3},
    ]
    cleaned = s1.deduplicate_consecutive_segments(segments)
    assert [seg["text"] for seg in cleaned] == ["आज हम सीखेंगे", "हिंग्लिश वाक्य"]


def test_normalize_transcript_text_collapses_word_and_phrase_loops() -> None:
    looped = "तो " * 30 + "बागा लिए " * 10 + "आज शुरू करते हैं"
    cleaned = s1.normalize_transcript_text(looped)
    assert cleaned == "तो तो बागा लिए बागा लिए आज शुरू करते हैं"


def test_transcribe_audio_file_preserves_english_windows(tmp_path: Path, monkeypatch) -> None:
    import array
    import wave

    wav_path = tmp_path / "mixed.wav"
    # 31 seconds of silence PCM -> 2 chunks (30s + 1s)
    samples = array.array("h", [0] * (16000 * 31))
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(samples.tobytes())

    transcriber = s1.HindiWhisperTranscriber.__new__(s1.HindiWhisperTranscriber)
    transcriber.model_size = "small"
    transcriber.device = "cpu"
    transcriber.beam_size = 1
    transcriber.model = object()

    langs_seen = []
    prompts_seen = []
    call_idx = {"n": 0}

    def fake_detect(chunk_waveform, default_lang="hi"):
        call_idx["n"] += 1
        return "en" if call_idx["n"] == 1 else "hi"

    def fake_window(waveform, lang, use_hinglish_prompt):
        langs_seen.append(lang)
        prompts_seen.append(use_hinglish_prompt)
        text = "We should go there." if lang == "en" else "यहाँ का पिज़्ज़ा अच्छा है।"
        return {"segments": [{"start": 0.0, "end": 1.0, "text": text}]}

    monkeypatch.setattr(transcriber, "_detect_chunk_language", fake_detect)
    monkeypatch.setattr(transcriber, "_transcribe_window", fake_window)

    transcript, segments, duration = transcriber.transcribe_audio_file(wav_path, language="hi")
    assert langs_seen == ["en", "hi"]
    assert prompts_seen == [True, True]
    assert transcript == "We should go there. यहाँ का पिज़्ज़ा अच्छा है।"
    assert segments[1]["start"] == pytest.approx(30.0)



