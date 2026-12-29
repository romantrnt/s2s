"""Sample-bounded voice reuse and click control. No capture data on disk."""

from collections import OrderedDict

import numpy as np
import soxr

from .audio import PCM


class VoiceCache:
    def __init__(self, voice, options):
        self.voice = voice
        self.options = options
        self.blocks = OrderedDict()
        self.seconds = 0.0

    def render(self, text):
        maximum = self.options.tts_cache_seconds
        if not maximum:
            yield from self.voice(text)
            return
        if text in self.blocks:
            self.blocks.move_to_end(text)
            for block in self.blocks[text][1]:
                yield PCM(block.samples.copy(), block.rate)
            return
        items = []
        seconds = 0.0
        for block in self.voice(text):
            seconds += len(block.samples) / block.rate
            if seconds <= maximum and len(items) < 512:
                items.append(PCM(block.samples.copy(), block.rate))
            else:
                items.clear()
                seconds = maximum + 1
            yield block
        # Only a fully consumed, successful phrase becomes eligible for reuse.
        if not items:
            return
        while self.blocks and (
            self.seconds + seconds > maximum or len(self.blocks) >= self.options.tts_cache_items
        ):
            _, (duration, _) = self.blocks.popitem(last=False)
            self.seconds -= duration
        self.blocks[text] = (seconds, items)
        self.seconds += seconds


class Edges:
    """Hold a bounded tail for release or a crossfade at phrase boundaries."""

    def __init__(self, settings, rate):
        self.cfg = settings
        self.rate = rate
        self.keep = round(rate * max(settings.overlap_ms, settings.release_ms) / 1000)
        self.tail = None
        self.start = True
        self.gap = False
        self.level = 1.0
        self.filter = None
        self.source_rate = None

    def _flush_filter(self):
        if self.filter is not None:
            samples = self.filter.resample_chunk(np.empty(0, np.float32), last=True)
            self.filter = None
            if len(samples):
                yield from self.push(PCM(samples.clip(-1, 1), self.rate))

    def accept(self, pcm):
        if self.cfg.streaming_resample or self.cfg.pcm_block_ms:
            if self.source_rate != pcm.rate:
                yield from self._flush_filter()
                self.source_rate = pcm.rate
            if pcm.rate != self.rate:
                if self.filter is None:
                    self.filter = soxr.ResampleStream(pcm.rate, self.rate, 1)
                samples = self.filter.resample_chunk(pcm.samples)
                if len(samples):
                    yield from self.push(PCM(samples.clip(-1, 1), self.rate))
                return
        yield from self.push(pcm)

    def end_phrase(self, *, final=False):
        yield from self._flush_filter()
        yield from self.finish(final=final)

    def push(self, pcm):
        x = pcm.at(self.rate).samples
        if self.cfg.target_rms_db is not None:
            rms = float(np.sqrt(np.mean(x * x)))
            peak = float(np.max(np.abs(x)))
            desired = (
                min(2.0, 10 ** (self.cfg.target_rms_db / 20) / rms) if rms > 0.005 else 1.0
            )
            next_level = self.level + (desired - self.level) * (
                1 - np.exp(-len(x) / (self.rate * 0.1))
            )
            x = x * np.minimum(
                np.linspace(self.level, next_level, len(x), dtype=np.float32),
                0.98 / max(peak, 0.001),
            )
            self.level = next_level
        if self.cfg.gain != 1:
            x = x * self.cfg.gain
        if self.start:
            self.start = False
            n = min(len(x) // 2, round(self.rate * self.cfg.attack_ms / 1000))
            if self.cfg.overlap_ms and self.tail is not None:
                old, self.tail = self.tail, None
                count = min(len(old), len(x))
                # Complementary raised cosines sum to one even for correlated signals.
                w = (0.5 - 0.5 * np.cos(np.arange(1, count + 1) * np.pi / (count + 1))).astype(
                    np.float32
                )
                joined = old[-count:] * (1 - w) + x[:count] * w
                yield PCM(np.concatenate((old[:-count], joined)), self.rate)
                x = x[count:]
                if not len(x):
                    return
            elif n and abs(x[0]) > 0.002:
                x = x.copy()
                x[:n] *= np.linspace(0, 1, n)
            if self.gap and self.cfg.silence_ms:
                yield PCM(
                    np.zeros(round(self.rate * self.cfg.silence_ms / 1000), np.float32),
                    self.rate,
                )
        if self.keep:
            if self.tail is not None:
                x = np.concatenate([self.tail, x])
            self.tail = x[-self.keep :].copy()
            x = x[: -self.keep]
        if len(x):
            yield PCM(x, self.rate)

    def finish(self, *, final=False):
        if self.cfg.overlap_ms:
            self.start = True
            if final and self.tail is not None:
                tail, self.tail = self.tail, None
                yield PCM(tail, self.rate)
            return
        self.start = self.gap = True
        if self.tail is not None:
            x, self.tail = self.tail, None
            x *= np.linspace(1, 0, len(x))
            yield PCM(x, self.rate)
