"""PortAudio I/O, loaded only by explicit live commands."""

import asyncio
import queue
import sys

import soxr

from .audio import Endpoint, select


class Speaker:
    def __init__(self, sd, cfg, echo=None):
        self.echo = echo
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
            if self.echo:
                self.echo.render(
                    block.samples[offset : offset + step],
                    self.stream.time + self.stream.latency,
                )
            if await asyncio.to_thread(
                self.stream.write, block.samples[offset : offset + step]
            ):
                if self.echo:
                    self.echo.reset()
                print("output underrun", file=sys.stderr)

    async def abort(self):
        self.stream.abort()
        if self.echo:
            self.echo.reset()

    def close(self):
        self.stream.close()


async def live(runtime, once=False):
    import sounddevice as sd

    options = runtime.config.audio
    from .echo import Echo

    for attempt in range(options.restart_limit + 1):
        echo = Echo(options.echo_delay_ms) if options.echo == "speex" and not once else None
        try:
            return await _session(runtime, once, sd, options, echo)
        except (OSError, sd.PortAudioError):
            if attempt == options.restart_limit:
                raise
            print("reopening audio streams", file=sys.stderr)
            await asyncio.sleep(0.2 * (attempt + 1))
        finally:
            if echo:
                echo.close()


async def _session(runtime, once, sd, options, echo):
    cfg = runtime.config.capture
    endpoint = Endpoint(cfg, options=options)
    device = select(sd.query_devices(), cfg.input_device, "input", cfg.channel + 1)
    frames = queue.Queue(cfg.backlog)
    overflow = False

    def callback(data, count, clock, status):
        nonlocal overflow
        try:
            frames.put_nowait((data[:, cfg.channel].copy(), clock.inputBufferAdcTime))
        except queue.Full:
            overflow = True
        if status:
            overflow = True

    def resampler():
        return soxr.ResampleStream(cfg.input_rate, 16000, 1)

    convert = resampler()
    speaker = None if once else Speaker(sd, cfg, echo)
    preview = None
    task = None

    async def partial(audio):
        try:
            runtime.partial_transcript(await runtime.transcribe(audio))
        except Exception as exc:
            print("preview failed", type(exc).__name__, file=sys.stderr)

    async def answer(audio):
        try:
            await runtime.run(audio, speaker)
            await asyncio.to_thread(speaker.stream.stop)
        except (OSError, sd.PortAudioError):
            raise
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
        ) as input_stream:
            while True:
                try:
                    x, adc = await asyncio.to_thread(frames.get, True, 0.2)
                except queue.Empty:
                    if not input_stream.active:
                        raise OSError("capture stopped") from None
                    continue
                if task and task.done():
                    task.result()
                    task = None
                if overflow:
                    if preview:
                        preview.cancel()
                    if echo:
                        echo.reset()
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
                if echo:
                    x = echo.capture(x, adc, speaker.stream.active)
                    if x is None:
                        endpoint.reset()
                        continue
                data = x if cfg.input_rate == 16000 else convert.resample_chunk(x)
                for event, audio in await asyncio.to_thread(
                    lambda data=data, playing=playing: list(endpoint.feed(data, playing))
                ):
                    if event == "onset" and playing:
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                        await speaker.abort()
                    if event == "partial":
                        if runtime.partial_transcript and (preview is None or preview.done()):
                            preview = asyncio.create_task(partial(audio))
                        continue
                    if audio is not None:
                        if preview:
                            preview.cancel()
                        if once:
                            return await runtime.transcribe(audio)
                        task = asyncio.create_task(answer(audio))
    finally:
        if preview:
            preview.cancel()
            await asyncio.gather(preview, return_exceptions=True)
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if speaker:
            speaker.close()
