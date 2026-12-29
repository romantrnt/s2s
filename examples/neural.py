"""Exercise two local neural models using synthetic speech and memory sinks."""

import argparse
import asyncio
import io
import json
import statistics
import time
from pathlib import Path

import numpy as np

from s2s_core import PCM, Config, Memory, Runtime

TEXT = "Доброе утро. Сегодня хорошая погода."


def verify(audio):
    if audio.rate != 24000 or not np.any(audio.samples):
        raise ValueError("expected non-silent mono audio at 24 kHz")
    return len(audio.samples)


async def main(config_path):
    cfg = Config.load(config_path)
    if (
        cfg.asr.engine != "whisper"
        or cfg.speech.engine != "piper"
        or cfg.service.chat
        or cfg.service.validator != "off"
        or cfg.rvc.enabled
        or cfg.chunks.sentences != 1
        or cfg.chunks.merge_opener
    ):
        raise ValueError("use the local neural preset with RVC disabled")

    events = []
    with Runtime(cfg, observe=events.append) as runtime:
        source = await runtime.render(TEXT, direct=True)
        print("source frames", verify(source))
        print("direct first PCM ms", next(e.ms for e in events if e.name == "first_pcm"))
        source = PCM.read(io.BytesIO(source.wav()))
        warm = []
        for turn in range(6):
            events.clear()
            reply = await runtime.render(source)
            times = {e.name: e.ms for e in events}
            if turn:
                warm.append(times["first_pcm"])
            print(
                json.dumps(
                    {
                        "turn": turn,
                        "frames": verify(reply),
                        "recognized_ms": times["recognized"],
                        "first_pcm_ms": times["first_pcm"],
                        "complete_ms": times["complete"],
                    }
                )
            )
        print("warm median first PCM ms", statistics.median(warm))
        transcript = await runtime.transcribe(source)
        if not transcript.strip():
            raise ValueError("empty transcript")
        print("recognized", repr(transcript))

        first_write = asyncio.Event()

        class Notify(Memory):
            async def write(self, block):
                await super().write(block)
                first_write.set()

        async def deltas():
            yield "Доброе у"
            yield "тро. Се"
            # The second sentence cannot finish until the first has reached the sink.
            await asyncio.wait_for(first_write.wait(), 20)
            yield "годня хорошая погода."

        sink = Notify()
        await runtime.run(deltas(), sink)
        if len(sink.blocks) < 2:
            raise RuntimeError("expected separate PCM deliveries")
        print("streamed blocks", len(sink.blocks), "frames", verify(sink.result()))

        blocked = asyncio.Event()

        class Gate(Memory):
            async def write(self, block):
                await super().write(block)
                blocked.set()
                await asyncio.Event().wait()

        gate = Gate()
        task = asyncio.create_task(runtime.run(TEXT, gate))
        await asyncio.wait_for(blocked.wait(), 20)
        start = time.perf_counter()
        runtime.cancel()
        try:
            await asyncio.wait_for(task, 5)
        except asyncio.CancelledError:
            if gate.blocks or events[-1].name != "cancelled":
                raise RuntimeError("sink was not cleared") from None
        else:
            raise RuntimeError("expected cancellation")
        print("sink cancellation ms", round((time.perf_counter() - start) * 1000, 2))
        print("recovery frames", verify(await runtime.render("Готово.", direct=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path, nargs="?", default="examples/neural.toml")
    asyncio.run(main(parser.parse_args().config))
