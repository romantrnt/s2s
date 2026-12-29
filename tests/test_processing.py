import asyncio
from importlib.util import find_spec
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless

import numpy as np

from s2s_core import PCM, Config, Endpoint, Normalizer, Runtime, SentenceChunker, inspect_audio
from s2s_core.diagnostics import whisper_result


class Processing(TestCase):
    def test_barge(self):
        c = Config(capture=dict(barge_min_rms=0.1, barge_confirm_ms=320))
        e = Endpoint(c.capture, lambda x: 0.95)

        def run(n, level):
            return [k for k, _ in e.feed(np.full(512 * n, level), True)]

        self.assertEqual(run(12, 0.08), [])
        self.assertEqual(run(9, 0.2), [])
        self.assertEqual(run(1, 0.08), [])
        self.assertEqual(run(9, 0.2), [])
        self.assertEqual(run(1, 0.2), ["onset"])
        e.reset()
        self.assertEqual([k for k, _ in e.feed(np.full(6 * 512, 0.08))], ["onset"])

    def test_targets(self):
        c = Config(chunks=dict(first_words=4, later_words=3))
        s = SentenceChunker(c.chunks)
        out = [
            b for x in "One two, three four five six seven eight nine ten." for b in s.feed(x)
        ] + s.flush()
        self.assertEqual(out, ["One two,", "three four five", "six seven eight", "nine ten."])
        self.assertEqual(s.feed("<s>One two three four five six.</s>"), [])
        self.assertEqual(len(s.flush()), 1)

    def test_pitch(self):
        for start, end, direction in [(160, 300, 1), (300, 160, -1)]:
            signal = 0.3 * np.sin(np.cumsum(2 * np.pi * np.linspace(start, end, 16000) / 16000))
            d = inspect_audio(PCM(signal, 16000))
            self.assertGreater(direction * d.terminal_change_st, 0.4)
        self.assertIsNone(inspect_audio(PCM(np.zeros(8000), 16000)).terminal_change_st)

    def test_confidence(self):
        row = SimpleNamespace(text=" ok", avg_logprob=-2.0, no_speech_prob=0.1)
        self.assertAlmostEqual(whisper_result([row]).quality, np.exp(-2))
        row.no_speech_prob = 0.99
        self.assertAlmostEqual(whisper_result([row]).quality, 0.01)
        for invalid in [-1, 2, float("nan"), True, None]:
            row.no_speech_prob = invalid
            self.assertIsNone(whisper_result([row]).quality)

    @skipUnless(find_spec("num2words"), "optional")
    def test_units(self):
        c = Config(profile=dict(units_ru=True, clock_ru=True))
        n = Normalizer(c.speech, c.profile)
        self.addCleanup(n.close)
        self.assertEqual(
            n("От 2 км до 21 км"), "От двух километров до двадцати одного километра"
        )
        self.assertEqual(n("11 ч 22 мин"), "одиннадцать часов двадцать две минуты")
        self.assertEqual(n("01:02 к 25 кг"), "один час две минуты к двадцати пяти килограммам")
        self.assertEqual(n('88:72 <t val="1 кг"/> 2.5 км'), '88:72 <t val="1 кг"/> 2.5 км')


class Pipeline(IsolatedAsyncioTestCase):
    async def test_pause(self):
        gate = asyncio.Event()

        async def tokens(text):
            yield "A complete thought. More"
            await gate.wait()
            yield " text."

        with Runtime(Config(chunks=dict(pause_ms=10)), chat=tokens) as r:
            replies = r.replies("hello")
            self.assertEqual(await asyncio.wait_for(anext(replies), 1), "A complete thought.")
            gate.set()
            self.assertEqual([x async for x in replies], ["More text."])

    async def test_close_waiting(self):
        ended = asyncio.Event()

        async def chat(text):
            try:
                yield "One sentence. Two"
                await asyncio.Event().wait()
            finally:
                ended.set()

        with Runtime(Config(chunks=dict(pause_ms=10)), chat=chat) as r:
            stream = r.replies("hey")
            self.assertEqual(await anext(stream), "One sentence.")
            await stream.aclose()
            self.assertTrue(ended.is_set())

    async def test_rate_and_queue(self):
        x = (0.5 * np.sin(np.arange(22050) * 0.08)).astype(np.float32)

        def voice(text):
            for i in range(0, len(x), 793):
                yield PCM(x[i : i + 793], 22050)

        events = []
        cfg = Config(audio=dict(pcm_block_ms=20, attack_ms=0), queue=1)
        with Runtime(cfg, voice=voice, observe=events.append) as r:
            y = await r.render("Test.")
        self.assertLessEqual(max(e.frames for e in events if e.name == "pcm_queued"), 441)
        self.assertEqual(len(y.samples), 24000)
        np.testing.assert_allclose(y.samples, PCM(x, 22050).at(24000).samples, atol=1e-5)

    async def test_device_receipts(self):
        from s2s_core.live import Speaker

        out = SimpleNamespace(active=True, write=lambda x: len(x) == 480)
        sd = SimpleNamespace(query_devices=lambda: [], OutputStream=lambda **kwargs: out)
        device = Speaker(sd, Config().capture)
        await device.write(PCM(np.zeros(750), 24000))
        self.assertIsNotNone(device.stats.first_write_ms)
        device.begin_turn()
        self.assertIsNone(device.stats.first_write_ms)

        def fail(samples):
            raise OSError()

        out.write = fail
        with self.assertRaises(OSError):
            await device.write(PCM(np.zeros(150), 24000))
        self.assertEqual(device.stats.failed_writes, 1)
        self.assertEqual(
            (device.stats.underflows, device.stats.writes, device.stats.frames), (1, 2, 750)
        )

    async def test_cancel_during_idle_flush(self):
        closed = asyncio.Event()
        checking = asyncio.Event()

        async def tokens(text):
            try:
                yield "One complete sentence. Next"
                await asyncio.Event().wait()
            finally:
                closed.set()

        async def validator(text):
            checking.set()
            await asyncio.Event().wait()

        with Runtime(
            Config(service=dict(validator="chunk"), chunks=dict(pause_ms=10)),
            chat=tokens,
            validator=validator,
        ) as r:
            job = asyncio.create_task(r.render("start"))
            await asyncio.wait_for(checking.wait(), 2)
            r.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await job
            self.assertTrue(closed.is_set())
