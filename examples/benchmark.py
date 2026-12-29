"""Report medians for identical synthetic turns. No microphone or speaker."""

import asyncio
import statistics
import time

from s2s_core import Runtime
from s2s_core.backends import espeak


async def main():
    source = espeak("two three", speed=150)
    events = []
    with Runtime(observe=events.append) as runtime:
        for i in range(6):
            events.clear()
            await runtime.render(source)
            print(
                "cold" if not i else "warm",
                *(
                    f"{e.name}={e.ms}"
                    for e in events
                    if e.name in ("recognized", "first_pcm", "complete")
                ),
            )
    from s2s_core import SentenceChunker

    text = "A long sentence with 2.5 units. Another sentence! “Ready?” Yes. " * 3
    runs = []
    for _ in range(50):
        start = time.perf_counter_ns()
        s = SentenceChunker()
        for char in text:
            s.feed(char)
        s.flush()
        runs.append((time.perf_counter_ns() - start) / 1000000)
    print("median segmentation ms", round(statistics.median(runs), 3))


if __name__ == "__main__":
    asyncio.run(main())
