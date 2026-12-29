from unittest import IsolatedAsyncioTestCase, TestCase

import numpy as np

from examples.stress_cases import CALIBRATION, HOLDOUT
from examples.stress_quality import score
from s2s_core import PCM, Config, Endpoint, Runtime, Stress, Vote
from s2s_core.config import AudioOptions
from s2s_core.output import Edges
from s2s_core.stress import decide


class Strategy(TestCase):
    def test_fixtures(self):
        held = sum(HOLDOUT.values(), [])
        self.assertEqual((len(CALIBRATION), len(held)), (32, 96))
        self.assertEqual(len(set(CALIBRATION + held)), 128)
        for line in CALIBRATION + held:
            self.assertEqual(line.count("+"), 1)
            self.assertIn(line[line.index("+") + 1], "аеёиоуыэюя")
            self.assertEqual(score(line, line), "ok")
            self.assertEqual(score(line, line.replace("+", "")), "skip")
        self.assertEqual(score("Висит зам+ок.", "Вис+ит з+амок."), "wrong")

    def test_pair(self):
        self.assertEqual(Stress().strategy, "balanced")

        def pair(p, a, strategy="balanced"):
            return decide("замок", p, a, "paired", strategy=strategy)[0]

        self.assertIsNone(pair(Vote(1, 0.99), Vote(3, 1)))
        self.assertIsNone(pair(Vote(1, 0.99), Vote(3, 1), "coverage"))
        self.assertEqual(pair(Vote(1, 0.4), Vote(1, 0.95)), 1)
        self.assertIsNone(pair(Vote(1, 0.4), Vote(1, 0.95), "conservative"))
        self.assertEqual(pair(None, Vote(1, 0.995)), 1)
        self.assertEqual(pair(Vote(1, 0.995), None), 1)
        self.assertIsNone(pair(None, Vote(1, 0.994)))
        self.assertIsNone(pair(Vote(0, 1), Vote(1, 1)))
        self.assertIsNone(pair(Vote(1, 0.7), Vote(1, 0.7)))
        self.assertEqual(pair(Vote(1, 0.7), Vote(1, 0.7), "coverage"), 1)


class Edits(IsolatedAsyncioTestCase):
    def test_gap(self):
        frames = np.tile(np.repeat([0.15, 0.0, 0.0, 0.0, 0.0], 512), 6).astype(np.float32)
        base = Endpoint(Config().capture)
        guarded = Endpoint(Config(capture=dict(onset_gap_ms=64)).capture)
        self.assertEqual([k for k, _ in base.feed(frames, True)], ["onset"])
        self.assertFalse(list(guarded.feed(frames, True)))
        self.assertEqual([k for k, _ in guarded.feed(np.full(3072, 0.15), True)], ["onset"])
        self.assertEqual([k for k, _ in guarded.feed(np.zeros(8192))], ["end"])

    def test_overlap(self):
        with self.assertRaises(ValueError):
            AudioOptions(overlap_ms=2, silence_ms=2)
        edge = Edges(AudioOptions(overlap_ms=5, attack_ms=0), 16000)
        result = []
        for size, level in [(800, 0.8), (800, -0.8)]:
            result.extend(edge.push(PCM(np.full(size, level), 16000)))
            result.extend(edge.finish())
        result.extend(edge.finish(final=True))
        x = np.concatenate([p.samples for p in result])
        self.assertEqual(len(x), 1520)
        self.assertLess(np.max(np.abs(np.diff(x))), 0.032)
        self.assertLessEqual(abs(x).max(), 0.801)

    async def test_end_to_end(self):
        def voice(text):
            yield PCM(np.full(500, 0.1), 16000)
            yield PCM(np.full(500, 0.1), 16000)

        c = Config(
            capture=dict(output_rate=16000),
            chunks=dict(sentences=1, merge_opener=False),
            audio=dict(overlap_ms=5),
        )
        with Runtime(c, voice=voice) as r:
            out = await r.render("First sentence. Second sentence.")
            self.assertEqual(len(out.samples), 1920)
            self.assertAlmostEqual(float(out.samples[-1]), 0.1)
            self.assertEqual(len((await r.render("Next.")).samples), 1000)
