import unittest
from importlib.util import find_spec
from shutil import which

import numpy as np

from s2s_core import (
    PCM,
    Config,
    Runtime,
    audio_stream,
    fallback_voice,
    pcm_frames,
    sphinx_stream,
)
from s2s_core.backends import espeak


def blocks(text):
    for _ in range(10):
        yield PCM(np.ones(1600) * 0.3, 16000)


class Transport(unittest.IsolatedAsyncioTestCase):
    async def test_early_close(self):
        with Runtime(Config(queue=1), voice=blocks) as r:
            async with audio_stream(r, "Hi.") as stream:
                self.assertEqual((await anext(stream)).rate, 24000)
            self.assertIsNone(r.active)
            async with audio_stream(r, "Hi.") as stream:
                self.assertEqual(sum([len(b.samples) async for b in stream]), 24000)

    async def test_application_fallback(self):
        log = []

        def fail(text):
            raise OSError

        def late(text):
            yield next(blocks(text))
            raise OSError

        self.assertEqual(len(list(fallback_voice(fail, blocks, notify=log.append)("Hi"))), 10)
        self.assertEqual(log, ["OSError"])
        with self.assertRaises(OSError):
            list(fallback_voice(late, blocks)("Hi"))

    async def test_replies(self):
        async def chat(text):
            yield "Thank "
            yield "you."

        with Runtime(chat=chat, voice=lambda text: self.fail()) as r:
            self.assertEqual([x async for x in r.replies("Hi")], ["Thank you."])

    async def test_rate_and_carry(self):
        async def chunks():
            data = bytes(48000 * 2)
            for i in range(0, len(data), 751):
                yield data[i : i + 751]

        self.assertEqual(
            sum([len(x.samples) async for x in pcm_frames(chunks(), 48000)]), 16000
        )

        async def cut():
            yield b"x"

        with self.assertRaises(ValueError):
            await anext(pcm_frames(cut()))

    async def test_level(self):
        with Runtime(Config(audio=dict(target_rms_db=-24)), voice=blocks) as r:
            x = (await r.render("Hi.")).samples
            self.assertLess(np.mean(x[-200:]), 0.09)

    @unittest.skipUnless(find_spec("pocketsphinx") and which("espeak"), "optional demo")
    async def test_decoder(self):
        data = espeak("two three", speed=150)

        async def chunks():
            packet = data.raw()
            for i in range(0, len(packet), 1001):
                yield packet[i : i + 1001]

        events = [
            e async for e in sphinx_stream(pcm_frames(chunks(), data.rate), interval_ms=100)
        ]
        self.assertEqual(events[-1][0], "end")
        self.assertTrue(events[-1][1])
        self.assertIn("partial", [k for k, _ in events])
