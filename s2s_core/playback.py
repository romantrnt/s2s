"""Single producer, single PortAudio callback. No model work in the callback."""

import asyncio
from time import perf_counter

import numpy as np

from .audio import select


class PlaybackBuffer:
    """Only the producer publishes written, only the consumer advances read."""

    def __init__(self, rate, options, stats):
        self.threshold = round(rate * options.prefill_ms / 1000)
        self.low = round(rate * options.low_water_ms / 1000)
        self.data = np.empty(round(rate * options.buffer_ms / 1000), np.float32)
        self.policy = options.underrun
        self.stats = stats
        self.written = self.read = 0
        self.refilling = True
        self.final = self.failed = False

    @property
    def pending(self):
        return self.written - self.read

    def put(self, x):
        if self.failed or self.final:
            raise OSError("closed playback buffer")
        n = min(len(x), len(self.data) - self.pending)
        pos = self.written % len(self.data)
        first = min(n, len(self.data) - pos)
        self.data[pos : pos + first] = x[:first]
        if first < n:
            self.data[: n - first] = x[first:n]
        self.written += n
        self.stats.enqueued_frames += n
        return n

    def pull(self, out):
        """Write one complete host block. False requests callback stop."""
        out.fill(0)
        n = self.pending
        stats = self.stats
        stats.callback_frames += len(out)
        if self.refilling and not self.final and n < self.threshold:
            stats.starved_frames += len(out)
            return True
        self.refilling = False
        count = min(n, len(out))
        pos = self.read % len(self.data)
        first = min(count, len(self.data) - pos)
        out[:first] = self.data[pos : pos + first]
        if first < count:
            out[first:count] = self.data[: count - first]
        self.read += count
        stats.frames += count
        if self.final and self.pending == 0:
            stats.padding_frames += len(out) - count
            return False
        if count < len(out):
            stats.starvations += 1
            stats.starved_frames += len(out) - count
            if self.policy == "abort":
                self.failed = True
                return False
        if not self.final and self.policy == "refill" and self.pending <= self.low:
            self.refilling = True
            stats.refills += 1
        return True

    def discard(self):
        # Call only after the host has stopped invoking the consumer.
        self.final = True
        self.stats.discarded_frames += self.pending
        self.read = self.written


class BufferedSpeaker:
    def __init__(self, sd, cfg, options, stats):
        self.rate = cfg.output_rate
        self.sd, self.options, self.stats = sd, options, stats
        self.ring = None
        self.running = False
        self.stream = sd.OutputStream(
            device=select(sd.query_devices(), cfg.output_device, "output"),
            samplerate=self.rate,
            channels=1,
            dtype="float32",
            latency="low",
            blocksize=self.rate // 100,
            callback=self.callback,
        )

    def begin_turn(self):
        if self.running:
            raise RuntimeError("previous output not drained")
        self.ring = PlaybackBuffer(self.rate, self.options, self.stats)
        self.started = perf_counter()
        self.stats.first_write_ms = None

    def callback(self, out, frames, clock, status):
        if status.output_underflow:
            self.stats.underflows += 1
        self.stats.writes += 1
        before = self.ring.read
        more = self.ring.pull(out[:, 0])
        if self.stats.first_write_ms is None and self.ring.read > before:
            self.stats.first_write_ms = 1000 * (perf_counter() - self.started)
        if not more:
            raise self.sd.CallbackStop

    def start(self):
        if not self.running:
            self.stream.start()
            self.running = True

    async def write(self, block):
        if block.rate != self.rate:
            raise ValueError("unexpected playback rate")
        offset = 0
        while offset < len(block.samples):
            if self.running and not self.stream.active:
                raise OSError("playback stopped")
            count = self.ring.put(block.samples[offset:])
            offset += count
            if self.ring.pending >= self.ring.threshold:
                self.start()
            if not count:
                await asyncio.sleep(0.002)

    async def finish(self):
        self.ring.final = True
        try:
            if self.ring.pending:
                self.start()
            async with asyncio.timeout(self.options.buffer_ms / 1000 + 2):
                while self.stream.active:
                    await asyncio.sleep(0.005)
            if self.running:
                self.stream.stop()
            self.running = False
            if self.ring.failed or self.ring.pending:
                raise OSError("incomplete playback")
        except BaseException:
            await self.abort()
            raise

    async def abort(self):
        if self.running:
            self.stream.abort()
        self.running = False
        if self.ring:
            self.ring.discard()

    def close(self):
        self.stream.close()
        if self.ring:
            self.ring.discard()
