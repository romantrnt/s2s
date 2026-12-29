"""PortAudio I/O, loaded only by explicit live commands."""

import asyncio
import queue
import sys

import soxr

from .audio import Endpoint, select


class Speaker:
    def __init__(self, sd, cfg):
        self.rate = cfg.output_rate
        device = select(sd.query_devices(), cfg.output_device, "output")
        self.stream = sd.OutputStream(
            device=device, samplerate=self.rate, channels=1, dtype="float32", latency="low"
        )

    async def write(self, block):
        if not self.stream.active:
            self.stream.start()
        step = self.rate // 50
        for offset in range(0, len(block.samples), step):
            if await asyncio.to_thread(
                self.stream.write, block.samples[offset : offset + step]
            ):
                print("output underrun", file=sys.stderr)

    async def abort(self):
        self.stream.abort()

    def close(self):
        self.stream.close()


async def live(runtime, once=False):
    import sounddevice as sd

    cfg = runtime.config.capture
    endpoint = Endpoint(cfg)
    device = select(sd.query_devices(), cfg.input_device, "input", cfg.channel + 1)
    frames = queue.Queue(cfg.backlog)
    overflow = False

    def callback(data, count, clock, status):
        nonlocal overflow
        try:
            frames.put_nowait(data[:, cfg.channel].copy())
        except queue.Full:
            overflow = True
        if status:
            overflow = True

    def resampler():
        return soxr.ResampleStream(cfg.input_rate, 16000, 1)

    convert = resampler()
    speaker = None if once else Speaker(sd, cfg)
    task = None

    async def answer(audio):
        try:
            await runtime.run(audio, speaker)
            await asyncio.to_thread(speaker.stream.stop)
        except Exception as exc:
            print("turn failed", type(exc).__name__, file=sys.stderr)

    try:
        with sd.InputStream(
            device=device,
            samplerate=cfg.input_rate,
            channels=cfg.channel + 1,
            blocksize=cfg.input_rate // 50,
            dtype="float32",
            callback=callback,
        ):
            while True:
                try:
                    x = await asyncio.to_thread(frames.get, True, 0.2)
                except queue.Empty:
                    continue
                if overflow:
                    overflow = False
                    endpoint.reset()
                    convert = resampler()
                    while not frames.empty():
                        frames.get_nowait()
                    print("capture gap, discarded partial turn", file=sys.stderr)
                    continue
                playing = task is not None and not task.done()
                if playing and not cfg.barge_in:
                    endpoint.reset()
                    continue
                data = convert.resample_chunk(x)
                for event, audio in await asyncio.to_thread(
                    lambda data=data, playing=playing: list(endpoint.feed(data, playing))
                ):
                    if event == "onset" and playing:
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                        await speaker.abort()
                    if audio is not None:
                        if once:
                            return await runtime.transcribe(audio)
                        task = asyncio.create_task(answer(audio))
    finally:
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if speaker:
            speaker.close()
