"""Application-owned transports. No sockets, devices or model imports at startup."""

import asyncio
from collections.abc import AsyncIterable, AsyncIterator, Callable, Iterable
from contextlib import aclosing, asynccontextmanager
from typing import TYPE_CHECKING, Protocol

import numpy as np
import soxr

from .audio import PCM

if TYPE_CHECKING:
    from .runtime import Runtime, Voice


class Transcriber(Protocol):
    def __call__(self, audio: PCM, /) -> str: ...


class Chat(Protocol):
    def __call__(self, text: str, /) -> AsyncIterable[str]: ...


def fallback_voice(
    primary: "Voice", secondary: "Voice", *, notify: Callable[[str], None] | None = None
):
    """An explicit opt-in to sharing text with a second provider, before output only."""

    def render(text: str) -> Iterable[PCM]:
        delivered = False
        try:
            for block in primary(text):
                if not isinstance(block, PCM):
                    raise TypeError("expected PCM")
                delivered = True
                yield block
            if not delivered:
                raise RuntimeError("no speech")
        except Exception as exc:
            if delivered:
                raise
            if notify:
                notify(type(exc).__name__)
            yield from secondary(text)

    return render


class _Channel:
    def __init__(self, size):
        self.queue = asyncio.Queue(size)
        self.stopped = False

    async def write(self, block):
        await self.queue.put(block)

    async def abort(self):
        self.stopped = True
        while not self.queue.empty():
            self.queue.get_nowait()


@asynccontextmanager
async def audio_stream(
    runtime: "Runtime", source: str | PCM | AsyncIterable[str], *, direct=False
):
    """Exiting the context cancels the producer even when a client stops reading."""
    channel = _Channel(runtime.config.queue)
    job = asyncio.create_task(runtime.run(source, channel, direct=direct))

    async def consume() -> AsyncIterator[PCM]:
        while not job.done() or not channel.queue.empty():
            if not channel.queue.empty():
                yield channel.queue.get_nowait()
                continue
            get = asyncio.create_task(channel.queue.get())
            try:
                await asyncio.wait((job, get), return_when=asyncio.FIRST_COMPLETED)
                if get.done() and not channel.stopped:
                    yield get.result()
            finally:
                get.cancel()
                await asyncio.gather(get, return_exceptions=True)
        await job

    try:
        async with aclosing(consume()) as stream:
            yield stream
    finally:
        job.cancel()
        await asyncio.gather(job, return_exceptions=True)


async def pcm_frames(chunks: AsyncIterable[bytes], rate: int = 16000) -> AsyncIterator[PCM]:
    """Decode mono little-endian s16 chunks, preserving odd byte splits and filter state."""
    if not 8000 <= rate <= 96000:
        raise ValueError("unsupported input rate")
    resampler = soxr.ResampleStream(rate, 16000, 1) if rate != 16000 else None
    carry = b""
    async for data in chunks:
        if len(data) > 2 * rate:
            raise ValueError("send at most one second per chunk")
        packet = carry + data
        n = len(packet) // 2
        carry = packet[n * 2 :]
        if n:
            x = np.frombuffer(packet, "<i2", count=n).astype(np.float32) / 32768
            if resampler:
                x = resampler.resample_chunk(x)
            if len(x):
                yield PCM(x.clip(-1, 1), 16000)
    if carry:
        raise ValueError("incomplete PCM sample")
    if resampler:
        tail = resampler.resample_chunk(np.empty(0, np.float32), last=True)
        if len(tail):
            yield PCM(tail.clip(-1, 1), 16000)


async def sphinx_stream(
    frames: AsyncIterable[PCM], *, interval_ms: int = 250
) -> AsyncIterator[tuple[str, str]]:
    """One utterance per input iterator. True incremental decoding with revisable hypotheses."""
    from pocketsphinx import Decoder

    if not 20 <= interval_ms <= 5000:
        raise ValueError("invalid preview interval")
    decoder = await asyncio.to_thread(Decoder, samprate=16000, loglevel="ERROR")
    decoder.start_utt()
    samples = 0
    previous = ""
    tick = interval_ms * 16
    async for frame in frames:
        if frame.rate != 16000:
            raise ValueError("need 16 kHz PCM")
        samples += len(frame.samples)
        if samples > 90 * 16000:
            raise ValueError("utterance exceeds 90 seconds")
        await asyncio.to_thread(decoder.process_raw, frame.raw(), False, False)
        if samples >= tick:
            tick = samples + interval_ms * 16
            hyp = decoder.hyp()
            if hyp and hyp.hypstr and hyp.hypstr != previous:
                previous = hyp.hypstr
                yield "partial", previous
    await asyncio.to_thread(decoder.end_utt)
    hyp = decoder.hyp()
    yield "end", hyp.hypstr if hyp else ""
