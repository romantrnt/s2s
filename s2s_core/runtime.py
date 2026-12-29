"""One Runtime owns one output lane. Engines can be reused across turns."""

import asyncio
import inspect
import time
from collections.abc import AsyncIterable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Protocol

import numpy as np

from .audio import PCM, Endpoint
from .backends import Recognizer, ServiceClient, Synthesizer, convert
from .config import Config
from .output import Edges, VoiceCache
from .stream import Chat, Transcriber
from .text import Normalizer, SentenceChunker


class Sink(Protocol):
    async def write(self, block: PCM) -> None: ...
    async def abort(self) -> None: ...


class Voice(Protocol):
    def __call__(self, text: str) -> Iterable[PCM]: ...


@dataclass(frozen=True)
class Event:
    name: str
    turn: int
    ms: float
    depth: int = 0
    frames: int = 0


class Rejected(ValueError):
    pass


class Memory:
    def __init__(self):
        self.blocks = []

    async def write(self, block):
        self.blocks.append(block)

    async def abort(self):
        self.blocks.clear()

    def result(self):
        if not self.blocks:
            raise ValueError("no audio")
        return PCM(np.concatenate([b.samples for b in self.blocks]), self.blocks[0].rate)


async def _literal(text):
    yield text


class Runtime:
    def __init__(
        self,
        config=None,
        *,
        recognizer: Transcriber | None = None,
        chat: Chat | None = None,
        voice: Voice | None = None,
        validator=None,
        normalize=None,
        converter=convert,
        postprocess=None,
        partial_transcript=None,
        observe=None,
    ):
        self.config = c = config or Config()
        self.api = ServiceClient(c.service)
        self.recognizer = recognizer or Recognizer(c.asr)
        self.chat = chat or (self.api.complete if c.service.chat else None)
        self.voice = voice or Synthesizer(c.speech)
        self.validator = validator or self.api.approve
        self.normalize = normalize or Normalizer(c.speech, c.profile, c.stress)
        self.owns_normalizer = normalize is None
        self.postprocess = postprocess
        self.partial_transcript = partial_transcript
        self.cache = VoiceCache(self.voice, c.audio)
        self.text_lane = ThreadPoolExecutor(1, thread_name_prefix="s2s-text")
        self.converter = converter
        self.observe = observe or (lambda event: None)
        self.generation = 0
        self.active = None
        self.lane = ThreadPoolExecutor(1, thread_name_prefix="s2s-voice")
        self.asr_lane = ThreadPoolExecutor(1, thread_name_prefix="s2s-asr")
        self.lock = asyncio.Lock()

    def cancel(self):
        if self.active and not self.active.done():
            self.active.cancel()

    def close(self):
        self.cancel()
        if self.owns_normalizer:
            self.normalize.close()
        self.cache.blocks.clear()
        for lane in (self.lane, self.asr_lane, self.text_lane):
            lane.shutdown(wait=False, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    async def transcribe(self, audio: PCM) -> str:
        async with asyncio.timeout(self.config.deadline):
            if self.config.asr.engine == "api":
                return await self.api.recognize(audio.at(16000), self.config.asr)
            return await asyncio.get_running_loop().run_in_executor(
                self.asr_lane, self.recognizer, audio
            )

    async def transcribe_stream(self, frames):
        """Yield revisable prefixes and final local ASR text for 16 kHz mono frames."""
        if self.config.asr.engine == "api":
            raise ValueError("streaming requires local ASR")
        detector = Endpoint(self.config.capture, options=self.config.audio)
        async for frame in frames:
            if frame.rate != 16000:
                raise ValueError("stream frames must be 16 kHz")
            for kind, audio in detector.feed(frame.samples):
                if audio is not None:
                    yield kind, await self.transcribe(audio)
        if detector.frames or len(detector.pending):
            for kind, audio in detector.feed(
                np.zeros(self.config.capture.silence_ms * 16 + 1024, np.float32)
            ):
                if audio is not None and kind != "partial":
                    yield kind, await self.transcribe(audio)

    async def _check(self, text):
        verdict = self.validator(text)
        if inspect.isawaitable(verdict):
            verdict = await verdict
        if verdict is not True:
            raise Rejected("speech rejected by validator")

    async def _chunks(self, stream: AsyncIterable[str], emit):
        cfg = self.config
        chunker = SentenceChunker(cfg.chunks)
        mode = cfg.service.validator
        total = 0
        pieces = []
        async for part in stream:
            if not isinstance(part, str):
                raise TypeError("expected text")
            if not part:
                continue
            if not total:
                emit("first_token")
            total += len(part)
            if total > cfg.max_chars:
                raise ValueError("text budget exceeded")
            if mode == "full":
                pieces.append(part)
            else:
                for block in chunker.feed(part):
                    yield block
        if mode == "full":
            full = "".join(pieces)
            await self._check(full)
            for block in chunker.feed(full):
                yield block
        for block in chunker.flush():
            yield block

    async def replies(self, source: str | PCM, *, direct=False):
        """Validated text blocks, before speech-specific normalization."""
        if isinstance(source, PCM):
            source = await self.transcribe(source)
        if not source.strip() or len(source) > self.config.max_chars:
            raise ValueError("empty or oversized input")
        stream = self.chat(source) if self.chat and not direct else _literal(source)
        chunks = self._chunks(stream, lambda _: None)
        end = asyncio.get_running_loop().time() + self.config.deadline
        try:
            while True:
                async with asyncio.timeout_at(end):
                    text = await anext(chunks, None)
                    if text is None:
                        return
                    if self.config.service.validator == "chunk":
                        await self._check(text)
                yield text
        finally:
            await chunks.aclose()
            if hasattr(stream, "aclose"):
                await stream.aclose()

    async def warmup(self, text="Ready", *, recognition=False):
        # Direct synthesis only. No microphone, network validator or speaker.
        loop = asyncio.get_running_loop()

        def load():
            if self.owns_normalizer:
                self.normalize.engine.warmup()
            for _ in self.cache.render(self.normalize(text)):
                pass

        if recognition and self.config.asr.engine == "api":
            raise ValueError("remote ASR warmup is disabled")
        work = [loop.run_in_executor(self.lane, load)]
        if recognition:
            work.append(self.transcribe(PCM(np.zeros(16000, np.float32), 16000)))
        await asyncio.gather(*work)

    async def render(self, source, **kwargs) -> PCM:
        sink = Memory()
        await self.run(source, sink, **kwargs)
        return sink.result()

    async def run(self, source, sink: Sink, *, direct=False):
        self.cancel()
        async with self.lock:
            self.active = asyncio.current_task()
            self.generation += 1
            turn = self.generation
            started = time.perf_counter()
            cfg = self.config
            textq = asyncio.Queue(cfg.queue)
            pcmq = asyncio.Queue(cfg.queue)
            rate = cfg.capture.output_rate
            loop = asyncio.get_running_loop()

            def emit(name, frames=0):
                self.observe(
                    Event(
                        name,
                        turn,
                        round((time.perf_counter() - started) * 1000, 2),
                        pcmq.qsize(),
                        frames,
                    )
                )

            boundary = object()

            async def produce():
                first = True
                text = source
                if isinstance(text, PCM):
                    text = await self.transcribe(text)
                    emit("recognized")
                if isinstance(text, str):
                    if not text.strip() or len(text) > cfg.max_chars:
                        raise ValueError("empty or oversized input")
                    stream = self.chat(text) if self.chat and not direct else _literal(text)
                else:
                    stream = text
                try:
                    async for block in self._chunks(stream, emit):
                        if cfg.service.validator == "chunk":
                            await self._check(block)
                        normalize = (
                            partial(self.normalize, first=first)
                            if self.owns_normalizer
                            else self.normalize
                        )
                        prepared = await loop.run_in_executor(self.text_lane, normalize, block)
                        first = False
                        if not prepared or len(prepared) > 4096:
                            raise ValueError("empty or oversized normalized text")
                        emit("normalized")
                        await textq.put(prepared)
                        emit("queued")
                finally:
                    if hasattr(stream, "aclose"):
                        await stream.aclose()
                await textq.put(None)

            async def synthesize():
                total = 0
                while (prepared := await textq.get()) is not None:
                    if cfg.audio.tts_cache_seconds and prepared in self.cache.blocks:
                        emit("tts_cache_hit")
                    iterator = await loop.run_in_executor(
                        self.lane, lambda prepared=prepared: iter(self.cache.render(prepared))
                    )
                    chunks = []
                    duration = 0
                    try:
                        while (
                            audio := await loop.run_in_executor(self.lane, next, iterator, None)
                        ) is not None:
                            duration += len(audio.samples) / audio.rate
                            if duration > 90:
                                raise ValueError("speech budget exceeded")
                            if cfg.rvc.enabled:
                                chunks.append(audio)
                                continue
                            total += len(audio.samples) / audio.rate
                            if total > 90:
                                raise ValueError("turn exceeds 90 seconds")
                            await pcmq.put(audio)
                            emit("pcm_queued", len(audio.samples))
                    finally:
                        if hasattr(iterator, "close"):
                            if asyncio.current_task().cancelling():
                                # Native calls cannot be preempted. Retire on the same lane
                                # without holding up cancellation of the output device.
                                self.lane.submit(iterator.close)
                            else:
                                await loop.run_in_executor(self.lane, iterator.close)
                    if not duration:
                        raise ValueError("synthesizer produced no audio")
                    if chunks:
                        native = chunks[0].rate
                        audio = PCM(
                            np.concatenate([x.at(native).samples for x in chunks]), native
                        )
                        try:
                            audio = await loop.run_in_executor(
                                self.lane, self.converter, audio, cfg.rvc
                            )
                            emit("converted")
                        except Exception:
                            if not cfg.rvc.fallback:
                                raise
                            emit("conversion_fallback")
                        total += len(audio.samples) / audio.rate
                        if total > 90:
                            raise ValueError("turn exceeds 90 seconds")
                        await pcmq.put(audio)
                        emit("pcm_queued", len(audio.samples))
                    if cfg.audio.release_ms or cfg.audio.silence_ms or cfg.audio.overlap_ms:
                        await pcmq.put(boundary)
                await pcmq.put(None)

            async def consume():
                first = True
                edges = Edges(cfg.audio, rate)
                frames = 0
                while True:
                    block = await pcmq.get()
                    outputs = (
                        edges.finish(final=block is None)
                        if block is None or block is boundary
                        else edges.push(block)
                    )
                    for output in outputs:
                        if self.postprocess is not None:
                            output = await loop.run_in_executor(None, self.postprocess, output)
                            if not isinstance(output, PCM) or output.rate != rate:
                                raise ValueError("postprocessor must return output-rate PCM")
                        frames += len(output.samples)
                        if frames > 90 * rate:
                            raise ValueError("output exceeds 90 seconds")
                        if first:
                            emit("first_pcm")
                        await sink.write(output)
                        emit("written", len(output.samples))
                        first = False
                    if block is None:
                        break
                if first:
                    raise ValueError("no speakable output")

            try:
                emit("start")
                async with asyncio.timeout(cfg.deadline):
                    try:
                        async with asyncio.TaskGroup() as tasks:
                            for fn in (produce, synthesize, consume):
                                tasks.create_task(fn())
                    except ExceptionGroup as group:
                        raise group.exceptions[0] from group
                emit("complete")
            except BaseException as exc:
                await sink.abort()
                emit("cancelled" if isinstance(exc, asyncio.CancelledError) else "failed")
                raise
            finally:
                self.active = None
