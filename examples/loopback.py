"""eSpeak → PCM transport → incremental ASR → bounded output stream. No devices."""

import asyncio

from s2s_core import Runtime, audio_stream, pcm_frames, sphinx_stream
from s2s_core.backends import espeak


async def main():
    sample = espeak("two three", speed=150)

    async def incoming():
        data = sample.raw()
        for i in range(0, len(data), 882):
            yield data[i : i + 882]

    async for kind, text in sphinx_stream(pcm_frames(incoming(), sample.rate), interval_ms=100):
        print(kind, text)
        if kind == "end" and text:
            with Runtime() as runtime:
                async with audio_stream(runtime, text, direct=True) as blocks:
                    seconds = 0.0
                    async for block in blocks:
                        seconds += len(block.samples) / block.rate
                    print(f"{seconds:.3f} seconds synthesized")


if __name__ == "__main__":
    asyncio.run(main())
