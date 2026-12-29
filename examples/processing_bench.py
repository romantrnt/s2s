"""Offline segmentation and rate-conversion checks using only generated input."""

import asyncio
from statistics import median
from time import perf_counter

import numpy as np

from s2s_core import PCM, Config, Runtime


async def run():
    async def prompt(text):
        yield "A complete sentence. Another"
        await asyncio.sleep(0.2)
        yield " thought."

    for pause in [0, 50]:
        times = []
        with Runtime(Config(chunks=dict(pause_ms=pause)), chat=prompt) as r:
            for _ in range(5):
                start = perf_counter()
                replies = r.replies("begin")
                await anext(replies)
                times.append((perf_counter() - start) * 1000)
                async for _ in replies:
                    pass
        print("pause_ms", pause, "median first text ms", round(median(times), 2))

    signal = PCM((0.5 * np.sin(np.arange(22050) * 0.08)).astype(np.float32), 22050)
    reference = signal.at(24000).samples

    def synth(text):
        for i in range(0, len(signal.samples), 793):
            yield PCM(signal.samples[i : i + 793], signal.rate)

    for stateful in (False, True):
        events = []
        cfg = Config(audio=dict(attack_ms=0, streaming_resample=stateful))
        with Runtime(cfg, voice=synth, observe=events.append) as r:
            x = (await r.render("Example.")).samples
        n = min(len(x), len(reference))
        print(
            "stateful",
            stateful,
            "output frames",
            len(x),
            "reference frames",
            len(reference),
            "common-prefix RMS error",
            float(np.sqrt(np.mean((x[:n] - reference[:n]) ** 2))),
        )
        if stateful:
            np.testing.assert_allclose(x, reference, atol=1e-5)


if __name__ == "__main__":
    asyncio.run(run())
