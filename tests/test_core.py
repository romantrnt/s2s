import asyncio
import unittest
from unittest.mock import patch

import numpy as np

from s2s_core import PCM, Config, Endpoint, Memory, Rejected, Runtime, SentenceChunker
from s2s_core.audio import select
from s2s_core.config import Boundaries
from s2s_core.text import Normalizer

tone = PCM(np.ones(512, dtype=np.float32) * 0.1, 16000)


def voice(text):
    yield tone
    yield tone


class Core(unittest.TestCase):
    def split(self, text):
        s = SentenceChunker(Boundaries(sentences=1, merge_opener=False))
        return [v for char in text for v in s.feed(char)] + s.flush()

    def test_numeric(self):
        self.assertEqual(self.split("Rate 2.5. More."), ["Rate 2.5.", "More."])
        self.assertEqual(
            self.split("На 2 янв. 2025 года. Готово!"), ["На 2 янв. 2025 года.", "Готово!"]
        )

    def test_quotes(self):
        self.assertEqual(
            self.split("She said “Go!” Then left."), ["She said “Go!”", "Then left."]
        )
        self.assertEqual(self.split("Dr. Ramos... ¿Sí?"), ["Dr. Ramos...", "¿Sí?"])

    def test_opener(self):
        s = SentenceChunker(Boundaries(sentences=1))
        self.assertEqual(s.feed("Hi!"), [])
        self.assertEqual(s.feed(" Take a seat. Next"), ["Hi! Take a seat."])
        self.assertEqual(s.flush(), ["Next"])
        self.assertEqual(s.flush(), [])

    def test_ceiling(self):
        s = SentenceChunker()
        with self.assertRaises(ValueError):
            s.feed("x" * 601)
        s = SentenceChunker()
        blocks = s.feed("word " * 800) + s.flush()
        self.assertLessEqual(max(map(len, blocks)), 600)
        self.assertEqual(sum(len(x.split()) for x in blocks), 800)

    def test_config(self):
        for data in [
            dict(queue=0),
            dict(capture={"sustain": 1}),
            dict(speech={"engine": "piper"}),
            dict(service={"base": "http://example.org"}),
            dict(typo=True),
        ]:
            with self.assertRaises(ValueError):
                Config(**data)
        with patch.dict("os.environ", {"S2S_RVC": "true"}):
            self.assertTrue(Config.load().rvc.enabled)

    def test_device(self):
        devices = [
            dict(name="USB", max_input_channels=1),
            dict(name="USB B", max_input_channels=2),
        ]
        self.assertEqual(select(devices, "usb", "input", 2), 1)
        with self.assertRaises(ValueError):
            select(devices, "USB", "input")
        with self.assertRaises(ValueError):
            select(devices, 0, "input", 2)

    def test_pcm(self):
        import io

        self.assertEqual(len(tone.at(24000).samples), 768)
        self.assertEqual(PCM.read(io.BytesIO(tone.wav())).rate, 16000)
        for data in [[], [float("nan")], [2]]:
            with self.assertRaises(ValueError):
                PCM(data, 16000)

    def test_endpoint(self):
        e = Endpoint(Config(capture=dict(preroll_ms=32, confirm_ms=64, silence_ms=64)).capture)
        x = np.repeat([0.0, 0.1, 0.1, 0.0, 0.0], 512)
        events = [event for part in np.array_split(x, 11) for event in e.feed(part)]
        self.assertEqual([k for k, _ in events], ["onset", "end"])
        self.assertEqual(len(events[-1][1].samples), len(x))
        self.assertEqual(list(e.feed(np.repeat([0.1, 0.0, 0.0], 512))), [("short", None)])

    def test_barge_threshold_and_limit(self):
        e = Endpoint(Config(capture=dict(limit_ms=512)).capture)
        self.assertFalse(list(e.feed(np.full(512 * 10, 0.035), True)))
        self.assertEqual(
            [k for k, _ in e.feed(np.full(512 * 16, 0.1), True)], ["onset", "limit"]
        )

    def test_lexicon(self):
        normalize = Normalizer(Config(speech=dict(lexicon={"замок": "з+амок"})).speech)
        self.assertEqual(normalize("  замок   замок abcзамок"), "з+амок з+амок abcзамок")


class Pipeline(unittest.IsolatedAsyncioTestCase):
    async def test_real_time(self):
        started = asyncio.Event()

        async def stream(text):
            yield "First sentence. Second sentence. T"
            await asyncio.wait_for(started.wait(), 2)
            yield "hird."

        events = []

        def report(e):
            if e.name == "written":
                started.set()
            events.append(e)

        with Runtime(
            Config(queue=1),
            voice=voice,
            chat=stream,
            recognizer=lambda x: "input",
            observe=report,
        ) as r:
            audio = await r.render(tone)
            self.assertEqual(len(audio.samples), 4 * 768)
            self.assertEqual(events[-1].name, "complete")
            self.assertEqual(max(e.depth for e in events), 1)
            self.assertEqual(sorted(e.ms for e in events), [e.ms for e in events])

    async def test_converted(self):
        calls = []

        def convert(audio, cfg):
            calls.append(len(audio.samples))
            return tone

        with Runtime(Config(rvc=dict(enabled=True)), voice=voice, converter=convert) as r:
            self.assertEqual(len((await r.render("yes")).samples), 768)
            self.assertEqual(calls, [1024])

    async def test_fallback(self):
        def fail(*args):
            raise RuntimeError()

        for fallback in (True, False):
            with Runtime(
                Config(rvc=dict(enabled=True, fallback=fallback)), voice=voice, converter=fail
            ) as r:
                if fallback:
                    await r.render("yes")
                else:
                    with self.assertRaises(RuntimeError):
                        await r.render("yes")

    async def test_reject(self):
        for mode in ("full", "chunk"):
            sink = Memory()
            with Runtime(
                Config(service=dict(validator=mode)), validator=lambda _: False, voice=voice
            ) as r:
                with self.assertRaises(Rejected):
                    await r.run("no", sink)
                self.assertEqual(sink.blocks, [])

    async def test_cancel_and_recover(self):
        reached = asyncio.Event()

        class Slow(Memory):
            async def write(self, block):
                reached.set()
                await asyncio.sleep(30)

        with Runtime(Config(queue=1), voice=voice) as r:
            active = asyncio.create_task(r.run("A. B. C. D. E.", Slow()))
            await asyncio.wait_for(reached.wait(), 2)
            r.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(active, 2)
            self.assertTrue(len((await r.render("retry")).samples))

    async def test_direct_and_budget(self):
        async def chat(_):
            yield "a" * 40

        with Runtime(Config(max_chars=32), voice=voice, chat=chat) as r:
            with self.assertRaises(ValueError):
                await r.render("test")
            await r.render("test", direct=True)

    async def test_backpressure(self):
        full = asyncio.Event()
        release = asyncio.Event()
        produced = []

        class Gate(Memory):
            async def write(self, block):
                await release.wait()
                await super().write(block)

        def many(_):
            for i in range(12):
                produced.append(i)
                yield tone

        events = []

        def report(e):
            if e.name == "pcm_queued":
                events.append(e.depth)
                if len(events) == 2:
                    full.set()

        with Runtime(Config(queue=1), voice=many, observe=report) as r:
            sink = Gate()
            task = asyncio.create_task(r.run("hello", sink))
            await asyncio.wait_for(full.wait(), 2)
            # One at the sink, one enqueued and at most one in the producer.
            self.assertLessEqual(len(produced), 3)
            release.set()
            await asyncio.wait_for(task, 2)
            self.assertEqual(len(sink.blocks), 12)
            self.assertEqual(events, [1] * 12)
