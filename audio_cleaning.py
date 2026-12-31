"""CPU-only waveform preparation for IDP. WAV input, no pretrained models.

Input layout is (samples,) or (samples, channels). The default profile preserves
the earlier baseline's high-level 16 kHz mono contract; the resampler differs.
No automatic denoising, trimming, gain adjustment, or feature extraction.
"""
from dataclasses import dataclass, asdict
from math import gcd
from pathlib import Path
import unicodedata
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

TARGET_RATE = 16000

@dataclass(frozen=True)
class CleaningConfig:
    remove_dc: bool = False
    peak_normalize: bool = False
    trim_silence: bool = False
    silence_dbfs: float = -45.0
    frame_ms: int = 20
    padding_ms: int = 100
    peak_target: float = 0.95

def normalize_transcript(text):
    if not isinstance(text, str):
        raise TypeError("Transcript must be text")
    return " ".join(unicodedata.normalize("NFC", text).split())

def _to_float(x):
    x = np.asarray(x)
    if x.ndim not in (1, 2) or not x.size:
        raise ValueError("Empty audio or unsupported array shape")
    if x.ndim == 2 and not 1 <= x.shape[1] <= 32:
        raise ValueError("Expected samples-first audio with 1–32 channels")
    if x.dtype.kind == "u":
        if x.dtype != np.uint8:
            raise ValueError("Unsupported unsigned PCM format")
        x = (x.astype(np.float64) - 128) / 128
    elif x.dtype.kind == "i":
        x = x.astype(np.float64) / (2 ** (x.dtype.itemsize * 8 - 1))
    elif x.dtype.kind == "f":
        x = x.astype(np.float64)
    else:
        raise ValueError("Unsupported sample type")
    if not np.isfinite(x).all():
        raise ValueError("Audio contains NaN or infinity")
    if np.max(np.abs(x)) > 2:
        raise ValueError("Float audio is outside supported amplitude bounds")
    return x

def _levels(x, sr, cfg):
    frame = max(1, round(sr * cfg.frame_ms / 1000))
    # Fraction of frames below fixed RMS threshold, not a speech detector.
    rms = np.array([np.sqrt(np.mean(x[i:i+frame] ** 2))
                    for i in range(0, len(x), frame)])
    quiet = rms < 10 ** (cfg.silence_dbfs / 20)
    return rms, quiet, frame

def audio_stats(x, sr, cfg):
    rms, quiet, _ = _levels(x, sr, cfg)
    return dict(sample_rate=int(sr), samples=len(x), channels=1 if x.ndim == 1 else x.shape[1],
                duration_seconds=len(x)/sr,
                peak=float(np.max(np.abs(x))), rms=float(np.sqrt(np.mean(x**2))),
                dc_offset=float(np.mean(x)),
                near_full_scale_fraction=float(np.mean(np.abs(x)>=0.999)),
                quiet_frame_fraction=float(np.mean(quiet)))

def prepare_audio(waveform, sr, config=None):
    cfg = config or CleaningConfig()
    if not isinstance(sr, (int,np.integer)) or not 1000 <= sr <= 384000:
        raise ValueError("Invalid or unsupported sample rate")
    if not (-100 < cfg.silence_dbfs < 0 and cfg.frame_ms > 0 and cfg.padding_ms >= 0
            and 0 < cfg.peak_target < 1):
        raise ValueError("Invalid cleaning configuration")
    x = _to_float(waveform)
    before = audio_stats(x,sr,cfg)
    y = x.mean(axis=1) if x.ndim == 2 else x.copy()
    if sr != TARGET_RATE:
        g = gcd(int(sr), TARGET_RATE)
        y = resample_poly(y, TARGET_RATE//g, int(sr)//g)
    if cfg.remove_dc:
        y = y - y.mean()
    if float(np.max(np.abs(y))) <= 1e-8:
        raise ValueError("No usable signal after mono conversion/processing")
    y = y.astype(np.float64, copy=False)
    _, quiet, frame = _levels(y, TARGET_RATE, cfg)
    trim_start, trim_end = 0, len(y)
    if cfg.trim_silence and np.any(~quiet):
        active = np.flatnonzero(~quiet)
        pad = round(TARGET_RATE * cfg.padding_ms / 1000)
        trim_start = max(0, int(active[0])*frame-pad)
        trim_end = min(len(y), (int(active[-1])+1)*frame+pad)
        y = y[trim_start:trim_end]
    gain = 1.0
    if cfg.peak_normalize:
        gain = cfg.peak_target / float(np.max(np.abs(y)))
        y = y * gain
    y = y.astype(np.float32)
    after = audio_stats(y, TARGET_RATE, cfg)
    flags = []
    if before["near_full_scale_fraction"] > 0:
        flags.append("source_near_full_scale")
    if after["peak"] > 1:
        flags.append("processed_peak_above_full_scale")
    if after["quiet_frame_fraction"] > 0.5:
        flags.append("many_quiet_frames")
    if abs(before["dc_offset"]) > 0.02:
        flags.append("possible_dc_offset")
    return y, TARGET_RATE, dict(config=asdict(cfg), before=before, after=after,
                                 flags=flags, trim_start_16k=trim_start,
                                 trim_end_16k=trim_end, applied_gain=gain)

def read_wav(path):
    return wavfile.read(Path(path))  # sample rate, samples

def write_wav(path, sr, waveform):
    # Float WAV preserves values without silent integer clipping or scaling.
    wavfile.write(Path(path), sr, waveform.astype(np.float32))
