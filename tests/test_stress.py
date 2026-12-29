import asyncio
import threading
import unittest
from ctypes.util import find_library
from importlib.util import find_spec

import numpy as np

from s2s_core import (
    PCM,
    Config,
    Endpoint,
    Normalizer,
    Profile,
    Runtime,
    Stress,
    StressEngine,
    Vote,
)
from s2s_core.accent_models import RUAccent
from s2s_core.config import AudioOptions, Speech
from s2s_core.echo import Echo
from s2s_core.stress import StressUnavailable, decide


def settings(**opts):
    return Stress(mode="paired", ru_dir="x", graph="x", tokenizer="x", **opts)


def primary(text):
    i = text.find("замок")
    return {(i, i + 5): Vote(1, 1, True)} if i >= 0 else {}


class Pair(unittest.TestCase):
    def test_gates(self):
        for vote, second, reason in [
            (Vote(1, 0.92, True), Vote(1, 0.8), "accepted"),
            (Vote(1, 0.919, True), Vote(1, 1), "weak"),
            (Vote(1, 0.995), Vote(1, 0.5), "accepted"),
            (Vote(1, 0.99), Vote(1, 0.79), "weak"),
            (Vote(1, 1), Vote(3, 1), "disagree"),
            (Vote(1, 1), Vote(1, float("nan")), "missing"),
            (Vote(0, 1), Vote(0, 1), "missing"),
        ]:
            self.assertEqual(decide("замок", vote, second, "paired")[1], reason)
        self.assertEqual(decide("замок", None, Vote(1, 0.94), "accentik")[1], "weak")

    def test_unattributed_score(self):
        row = dict(
            word="замок",
            out="з+амок",
            source="homograph",
            start=0,
            end=5,
            prob=0.99,
            cands=["з+амок", "зам+ок"],
            probs=[0.01, 0.99],
        )
        self.assertFalse(RUAccent.votes("замок", [row]))

    def test_parallel(self):
        barrier = threading.Barrier(2, timeout=1)

        def vote(text):
            barrier.wait()
            return primary(text)

        with StressEngine(
            settings(cache=1, later_ms=1500), providers=dict(ruaccent=vote, accentik=vote)
        ) as engine:
            self.assertEqual(asyncio.run(engine.annotate("замок")), "з+амок")
            self.assertEqual(engine("замок"), "з+амок")
            self.assertEqual(engine.stats["hit"], 1)
            engine("новый замок")
            self.assertEqual(list(engine.cache), ["новый замок"])

    def test_unavailable(self):
        def fail(text):
            raise OSError

        for action, expected in [("abstain", "замок"), ("ruaccent", "з+амок"), ("error", None)]:
            with StressEngine(
                settings(fallback=action, cache=1),
                providers=dict(ruaccent=primary, accentik=fail),
            ) as engine:
                if expected:
                    self.assertEqual(engine("замок"), expected)
                else:
                    self.assertRaises(StressUnavailable, engine, "замок")
                self.assertFalse(engine.cache)

    def test_timeout_has_no_backlog(self):
        gate = threading.Event()

        def slow(text):
            if text == "замок":
                gate.wait(2)
            return primary(text)

        try:
            with StressEngine(
                settings(later_ms=30), providers=dict(ruaccent=primary, accentik=slow)
            ) as e:
                self.assertEqual(e("замок"), "замок")
                self.assertEqual(e("замок рядом"), "замок рядом")
                self.assertEqual(e.stats["busy"], 1)
                gate.set()
                e.pending["accentik"].result(timeout=1)
                self.assertEqual(e("рядом замок"), "рядом з+амок")
        finally:
            gate.set()

    def test_preservation(self):
        profile = Profile(
            abbreviations={"ул.": "улица"},
            pronunciations={"Москва": "Москв+а"},
            homographs=[dict(word="замок", before="дверной", reading="зам+ок")],
        )
        n = Normalizer(
            Speech(), profile, settings(), providers=dict(ruaccent=primary, accentik=primary)
        )
        self.addCleanup(n.close)
        self.assertEqual(n("Москв+а и замок"), "Москв+а и з+амок")
        self.assertEqual(n("Москв́а и замок"), "Москв́а и з+амок")
        self.assertEqual(
            n('ул. Москва <x a="Москва  42">дверной замок</x>'),
            'улица Москв+а <x a="Москва  42">дверной зам+ок</x>',
        )
        self.assertEqual(
            n("зам+ок https://a/Москва `Москва` {{Москва}}"),
            "зам+ок https://a/Москва `Москва` {{Москва}}",
        )
        self.assertEqual(n("ёлка"), "ёлка")

    @unittest.skipUnless(find_spec("num2words"), "optional num2words")
    def test_numbers(self):
        n = Normalizer(Speech(numbers_ru=True), Profile(dates_ru=True))
        self.addCleanup(n.close)
        self.assertIn("февраля", n("2024-02-29"))
        self.assertEqual(n("31.02.2025"), "31.02.2025")
        self.assertEqual(n("007"), "ноль ноль семь")
        self.assertIn("минус", n("-2,5"))


class Sound(unittest.IsolatedAsyncioTestCase):
    async def test_reuse_edges(self):
        called = []

        def voice(text):
            called.append(text)
            yield PCM(np.ones(800), 16000)

        cfg = Config(
            audio=dict(tts_cache_seconds=1, gain=0.5, release_ms=5),
            capture=dict(output_rate=16000),
        )
        with Runtime(cfg, voice=voice, postprocess=lambda b: PCM(b.samples * 0.5, b.rate)) as r:
            for _ in range(2):
                x = (await r.render("hello")).samples
                self.assertEqual((len(x), x[0], x[-1], x.max()), (800, 0, 0, 0.25))
            self.assertEqual(called, ["hello"])

    async def test_stream(self):
        async def frames():
            yield PCM(np.ones(8192), 16000)

        with Runtime(
            Config(audio=dict(transcript_windows=4)), recognizer=lambda p: str(len(p.samples))
        ) as r:
            events = [k async for k, _ in r.transcribe_stream(frames())]
            self.assertIn("partial", events)
            self.assertEqual(events[-1], "end")

    def test_noise_gate(self):
        detector = Endpoint(Config().capture, lambda x: 1, options=AudioOptions(min_rms=0.05))
        self.assertFalse(list(detector.feed(np.full(8192, 0.01))))

    @unittest.skipUnless(find_library("speexdsp"), "optional native DSP")
    def test_clock(self):
        e = Echo(10)
        self.addCleanup(e.close)
        data = np.sin(np.arange(320) * 0.2).astype(np.float32) * 0.2
        self.assertIsNone(e.capture(data, 1, True))
        for i in range(20):
            e.render(data, 1 + i * 0.02)
            x = e.capture(data, 1.01 + i * 0.02, True)
            self.assertTrue(np.isfinite(x).all())
        self.assertIsNone(e.capture(data, 2, True))
        self.assertFalse(e.history)
