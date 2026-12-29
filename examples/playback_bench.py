"""Deterministic callback simulation. No audio device, wall clock or speaker."""

import numpy as np

from s2s_core.config import AudioOptions
from s2s_core.live import DeviceStats
from s2s_core.playback import PlaybackBuffer


def simulate(target):
    rate = 24000
    arrivals = [0, 40, 140, 160, 180]
    block_size = rate * 40 // 1000
    source = np.linspace(0.01, 0.9, len(arrivals) * block_size, dtype=np.float32)
    stats = DeviceStats()
    ring = PlaybackBuffer(rate, AudioOptions(prefill_ms=target), stats)
    first = None
    heard = []
    for now in range(0, 1000, 10):
        if now in arrivals:
            i = arrivals.index(now) * block_size
            if ring.put(source[i : i + block_size]) != block_size:
                raise AssertionError("overflow")
            if now == arrivals[-1]:
                ring.final = True
        if first is None:
            if ring.pending < ring.threshold and not ring.final:
                continue
            first = now
        out = np.zeros(rate // 100, dtype=np.float32)
        before = ring.read
        more = ring.pull(out)
        heard.append(out[: ring.read - before])
        if not more:
            break
    np.testing.assert_array_equal(np.concatenate(heard), source)
    assert stats.callback_frames == stats.frames + stats.padding_frames + stats.starved_frames
    return first, stats


if __name__ == "__main__":
    for target in (10, 80, 120):
        start, stats = simulate(target)
        print(
            "target ms",
            target,
            "first callback ms",
            start,
            "inserted ms",
            stats.starved_frames / 24,
            "content frames",
            stats.frames,
        )
