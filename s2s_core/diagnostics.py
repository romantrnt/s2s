"""Content-free audio measurements. No recording, playback, or model loading."""

from dataclasses import dataclass
from math import exp, isfinite
from statistics import fmean

import numpy as np

from .audio import PCM


@dataclass(frozen=True)
class Transcript:
    text: str
    quality: float | None = None
    speech_score: float | None = None
    token_score: float | None = None


def whisper_result(parts):
    """Reduce segment metadata without treating either proxy as calibrated accuracy."""
    text = []
    speech = []
    scores = []
    valid = True
    for part in parts:
        text.append(part.text)
        p = getattr(part, "no_speech_prob", None)
        logp = getattr(part, "avg_logprob", None)
        if not (
            type(p) in (int, float)
            and 0 <= p <= 1
            and type(logp) in (int, float)
            and isfinite(logp)
            and logp <= 0
        ):
            valid = False
            continue
        speech.append(1 - p)
        scores.append(logp)
    result = "".join(text).strip()
    if not valid or not speech or not result:
        return Transcript(result)
    signal = fmean(speech)
    token = exp(fmean(scores))
    return Transcript(result, min(signal, token), signal, token)


@dataclass(frozen=True)
class SignalStats:
    rate: int
    frames: int
    peak: float
    rms: float
    near_clip: int
    voiced_windows: int
    median_pitch_hz: float | None
    terminal_change_st: float | None


def _pitch(frame):
    x = frame.astype(np.float64)
    x -= x.mean()
    if np.mean(x * x) < 1e-5:
        return None
    # Compare overlap-normalized autocorrelation at plausible integer lags.
    # Prefer an early strong peak to a multiple of the fundamental period.
    lags = np.arange(22, 201)
    sums = np.cumsum(np.r_[0.0, x * x])
    denominator = np.sqrt(sums[-1 - lags] * (sums[-1] - sums[lags]))
    corr = np.correlate(x, x, "full")[len(x) - 1 + lags] / np.maximum(denominator, 1e-12)
    peaks = (
        np.flatnonzero(
            (corr[1:-1] >= corr[:-2])
            & (corr[1:-1] > corr[2:])
            & (corr[1:-1] >= max(0.7, 0.92 * corr.max()))
        )
        + 1
    )
    if not len(peaks):
        return None
    return 16000 / float(lags[peaks[0]])


def inspect_audio(audio: PCM) -> SignalStats:
    """Pitch uses up to the last two seconds ending near the last active frame."""
    x = audio.samples
    tail = x[-audio.rate * 4 :]
    active = np.flatnonzero(np.abs(tail) > 0.01)
    f = []
    if len(active):
        end = int(active[-1]) + 1
        last = PCM(tail[max(0, end - audio.rate * 2) : end], audio.rate)
        if len(last.samples) >= last.rate * 0.04:
            samples = last.at(16000).samples
            for i in range(0, len(samples) - 639, 160):
                hz = _pitch(samples[i : i + 640])
                if hz is not None:
                    f.append(hz)
    pitch = delta = None
    if len(f) >= 8:
        pitch = float(np.median(f))
        delta = float(12 * np.log2(np.median(f[-4:]) / np.median(f[-min(20, len(f)) : -4])))
    return SignalStats(
        audio.rate,
        len(x),
        float(np.max(np.abs(x))),
        float(np.sqrt(np.mean(x * x))),
        int(np.count_nonzero(np.abs(x) >= 0.999)),
        len(f),
        pitch,
        delta,
    )
