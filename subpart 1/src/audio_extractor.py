"""YouTube audio extraction and normalization for Subpart 1.

Downloads audio safely with `yt-dlp` (single video, sanitized filename) and
converts it to 16 kHz mono PCM WAV using system `ffmpeg` or `imageio-ffmpeg`.
"""

from __future__ import annotations

import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

ALLOWED_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}


@dataclass(frozen=True)
class AudioExtractionResult:
    """Metadata and path for an extracted 16 kHz mono WAV file."""

    video_id: str
    title: str
    duration_sec: float
    audio_path: Path


def validate_youtube_url(url: str) -> str:
    """Validate that `url` points to a YouTube video and return a clean string."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("YouTube URL cannot be empty.")

    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Invalid URL scheme '{parsed.scheme}'. Expected http or https.")

    host = parsed.netloc.lower().split(":")[0]
    if host not in ALLOWED_YOUTUBE_HOSTS:
        raise ValueError(f"Unsupported host '{host}'. Please provide a valid YouTube URL.")

    if host in {"youtu.be", "www.youtu.be"}:
        video_id = parsed.path.strip("/").split("/")[0]
        if not video_id:
            raise ValueError("Missing video ID in youtu.be URL.")
        return cleaned

    query_params = parse_qs(parsed.query)
    if query_params.get("v") and query_params["v"][0].strip():
        return cleaned

    path_parts = [p for p in parsed.path.split("/") if p]
    if len(path_parts) >= 2 and path_parts[0] in {"shorts", "live", "embed", "v"}:
        return cleaned

    raise ValueError("Could not find a valid YouTube video ID in the provided URL.")


def resolve_ffmpeg_executable() -> str:
    """Locate `ffmpeg` on PATH or fall back to `imageio-ffmpeg` binary."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg  # type: ignore

        bundled_ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled_ffmpeg and Path(bundled_ffmpeg).exists():
            return bundled_ffmpeg
    except Exception:
        pass

    raise RuntimeError(
        "ffmpeg executable not found. Install ffmpeg or run: pip install imageio-ffmpeg"
    )


def convert_to_16k_mono_wav(
    input_media_path: Path,
    output_wav_path: Path,
    ffmpeg_exe: Optional[str] = None,
) -> Path:
    """Convert any audio/video file to 16 kHz mono 16-bit PCM WAV."""
    if not input_media_path.exists():
        raise FileNotFoundError(f"Input media file not found: {input_media_path}")

    ffmpeg_bin = ffmpeg_exe or resolve_ffmpeg_executable()
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(input_media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not output_wav_path.exists() or output_wav_path.stat().st_size == 0:
        err_tail = (proc.stderr or proc.stdout or "Unknown ffmpeg error").strip()[-500:]
        raise RuntimeError(f"ffmpeg failed converting audio to WAV: {err_tail}")

    return output_wav_path


def download_youtube_audio(
    youtube_url: str,
    output_dir: Path | str = "downloads",
) -> AudioExtractionResult:
    """Download YouTube audio and normalize it to a 16 kHz mono WAV file."""
    clean_url = validate_youtube_url(youtube_url)
    ffmpeg_exe = resolve_ffmpeg_executable()

    try:
        import yt_dlp  # type: ignore
    except ImportError as exc:
        raise RuntimeError("yt-dlp is not installed. Run: pip install yt-dlp") from exc

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex[:10]
    raw_template = str(target_dir / f"raw_{job_id}.%(ext)s")
    wav_path = target_dir / f"audio_{job_id}.wav"

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": raw_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "retries": 3,
        "socket_timeout": 30,
        "ffmpeg_location": str(Path(ffmpeg_exe).parent),
    }

    downloaded_file: Optional[Path] = None
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(clean_url, download=True)
            if not info:
                raise RuntimeError("yt-dlp returned empty metadata for this URL.")

            prepared = Path(ydl.prepare_filename(info))
            if prepared.exists():
                downloaded_file = prepared
            else:
                matches = list(target_dir.glob(f"raw_{job_id}.*"))
                if matches:
                    downloaded_file = matches[0]

            if not downloaded_file or not downloaded_file.exists():
                raise RuntimeError("Downloaded audio file could not be located on disk.")

            convert_to_16k_mono_wav(downloaded_file, wav_path, ffmpeg_exe=ffmpeg_exe)

            return AudioExtractionResult(
                video_id=str(info.get("id") or job_id),
                title=str(info.get("title") or "Untitled YouTube Video"),
                duration_sec=float(info.get("duration") or 0.0),
                audio_path=wav_path,
            )
    except yt_dlp.utils.DownloadError as exc:
        raise RuntimeError(
            "Failed to download YouTube audio. The video may be private, age-restricted, "
            f"unavailable, or yt-dlp may need updating (`pip install -U yt-dlp`). Details: {exc}"
        ) from exc
    finally:
        if downloaded_file and downloaded_file.exists():
            try:
                downloaded_file.unlink()
            except OSError:
                pass
