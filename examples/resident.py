"""Time real local synthesis using an installed voice and intentional cold starts."""

import argparse
import asyncio
from statistics import median
from time import perf_counter

from s2s_core import Config, Runtime


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--text", default="Доброе утро.")
    args = parser.parse_args()
    c = Config.load(args.config)
    if not c.speech.resident or c.audio.tts_cache_seconds or c.rvc.enabled:
        parser.error("set speech.resident=true, disable caching and RVC")
    events = []
    with Runtime(c, observe=events.append) as runtime:
        clock = perf_counter()
        await runtime.warmup(args.text)
        print("warmup ms", round((perf_counter() - clock) * 1000, 2))
        timings = []
        for _ in range(5):
            events.clear()
            audio = await runtime.render(args.text, direct=True)
            first = next(e.ms for e in events if e.name == "first_pcm")
            timings.append(first)
            print("first PCM ms", first, "frames", len(audio.samples), "Hz", audio.rate)
        w = runtime.speech_worker
        print(
            "median first PCM ms", median(timings), "requests", w.requests, "starts", w.starts
        )
        if w.starts != 1 or w.requests < 6:
            raise RuntimeError("worker not reused")


if __name__ == "__main__":
    asyncio.run(main())
