"""Audio edges use mono float32 arrays and explicit sample rates."""

import io
import wave
from dataclasses import dataclass

import numpy as np
import soxr


@dataclass(frozen=True)
class PCM:
    samples: np.ndarray
    rate: int

    def __post_init__(self):
        if not 8000 <= self.rate <= 192000:
            raise ValueError("unsupported rate")
        x = np.asarray(self.samples, dtype=np.float32)
        if x.ndim != 1 or not 0 < len(x) <= self.rate * 90 or not np.isfinite(x).all():
            raise ValueError("expected finite mono PCM up to 90 s")
        if np.max(np.abs(x)) > 1.001:
            raise ValueError("PCM out of range")
        object.__setattr__(self, "samples", x)

    def at(self, rate):
        if rate == self.rate:
            return self
        return PCM(soxr.resample(self.samples, self.rate, rate).clip(-1, 1), rate)

    def raw(self):
        return np.rint(self.samples * 32767).astype("<i2").tobytes()

    def wav(self):
        data = io.BytesIO()
        with wave.open(data, "wb") as stream:
            stream.setparams((1, 2, self.rate, 0, "NONE", ""))
            stream.writeframes(self.raw())
        return data.getvalue()

    @classmethod
    def read(cls, source, channel=0):
        with wave.open(source, "rb") as stream:
            rate = stream.getframerate()
            if (
                stream.getsampwidth() != 2
                or not 0 <= channel < stream.getnchannels()
                or stream.getnchannels() > 32
                or not 8000 <= rate <= 192000
            ):
                raise ValueError("expected PCM16 WAV and valid channel")
            if stream.getnframes() > 90 * rate:
                raise ValueError("input exceeds 90 s")
            raw = stream.readframes(stream.getnframes())
            if len(raw) != stream.getnframes() * stream.getnchannels() * 2:
                raise ValueError("truncated WAV")
            return cls(
                np.frombuffer(raw, "<i2")[channel :: stream.getnchannels()] / 32768, rate
            )


def select(devices, selector, direction, channels=1):
    if selector is None:
        return None
    ids = [
        i
        for i, d in enumerate(devices)
        if d["max_" + direction + "_channels"] >= channels
        and (
            i == selector
            if isinstance(selector, int)
            else selector.casefold() in d["name"].casefold()
        )
    ]
    if len(ids) != 1:
        raise ValueError(f"{direction} device missing or ambiguous, run s2s devices")
    return ids[0]


class Endpoint:
    """One capture owner. The detector consumes exactly 32 ms per window."""

    def __init__(self, cfg, detector=None, *, options=None):
        from .config import AudioOptions

        self.options = options or AudioOptions()
        self.cfg = cfg
        self.detector = detector
        if detector is None and cfg.vad == "silero":
            import torch
            from silero_vad import load_silero_vad

            model = load_silero_vad()
            self.detector = lambda x: float(model(torch.from_numpy(x), 16000))
            self.reset_model = model.reset_states
        self.reset()

    def reset(self):
        if hasattr(self, "reset_model"):
            self.reset_model()
        self.pending = np.empty(0, np.float32)
        self.pre = np.empty(0, np.float32)
        self.noise = 0.002
        self.frames = []
        self.voiced = self.quiet = 0
        self.confirmed = False

    def feed(self, samples, playing=False):
        cfg = self.cfg
        data = np.concatenate((self.pending, samples))
        count = len(data) // 512
        self.pending = data[count * 512 :].copy()
        for x in data[: count * 512].reshape(count, 512):
            rms = float(np.sqrt(np.mean(x * x)))
            score = self.detector(x) if self.detector else min(1.0, 12 * rms)
            threshold = cfg.sustain if self.frames else cfg.onset
            if playing:
                threshold = max(
                    threshold, cfg.barge_sustain if self.frames else cfg.barge_onset
                )
            speaking = score >= threshold
            if not self.frames:
                if not speaking:
                    self.noise = 0.96 * self.noise + 0.04 * min(
                        rms, 2.5 * max(0.001, self.noise)
                    )
                speaking = speaking and rms >= max(
                    self.options.min_rms,
                    self.options.noise_ratio * self.noise,
                    cfg.barge_min_rms if playing else 0,
                )
            if not self.frames and not speaking:
                if cfg.preroll_ms:
                    self.pre = np.concatenate((self.pre, x))[-cfg.preroll_ms * 16 :]
                continue
            self.frames.append(x.copy())
            self.quiet = 0 if speaking else self.quiet + 32
            strict = playing and bool(cfg.barge_confirm_ms or cfg.barge_min_rms)
            if (
                strict
                and not self.confirmed
                and (score < max(cfg.barge_onset, cfg.onset) or rms < cfg.barge_min_rms)
            ):
                self.voiced = 0
            elif speaking:
                self.voiced += 32
            if (
                not self.confirmed
                and cfg.onset_gap_ms is not None
                and self.quiet > cfg.onset_gap_ms
            ):
                if cfg.preroll_ms:
                    self.pre = np.concatenate([self.pre, *self.frames])[
                        -cfg.preroll_ms * 16 :
                    ].copy()
                self.frames = []
                self.voiced = self.quiet = 0
                continue
            if not self.confirmed and self.voiced >= (
                max(cfg.confirm_ms, cfg.barge_confirm_ms) if playing else cfg.confirm_ms
            ):
                self.confirmed = True
                yield "onset", None
            cap = len(self.frames) * 32 >= cfg.limit_ms
            every = self.options.transcript_windows
            if (
                every
                and self.confirmed
                and not cap
                and self.quiet == 0
                and len(self.frames) % every == 0
            ):
                yield "partial", PCM(np.concatenate([self.pre, *self.frames]), 16000)
            if cap or self.quiet >= cfg.silence_ms:
                audio = (
                    PCM(np.concatenate([self.pre, *self.frames]), 16000)
                    if self.confirmed
                    else None
                )
                self.frames = []
                self.pre = np.empty(0, np.float32)
                self.confirmed = False
                self.voiced = self.quiet = 0
                yield ("limit" if cap else "end") if audio else "short", audio
