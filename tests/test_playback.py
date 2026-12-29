from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase

import numpy as np

from s2s_core import PCM, Config
from s2s_core.config import AudioOptions
from s2s_core.live import DeviceStats, speaker_for
from s2s_core.playback import PlaybackBuffer


class Playback(IsolatedAsyncioTestCase):
    def test_watermark(self):
        stats = DeviceStats()
        ring = PlaybackBuffer(
            16000, AudioOptions(prefill_ms=20, low_water_ms=5, buffer_ms=30), stats
        )
        signal = np.linspace(-1, 1, 960, dtype=np.float32)
        out = np.empty(120, np.float32)
        self.assertEqual(ring.put(signal[:320]), 320)
        for offset in (0, 120):
            ring.pull(out)
            np.testing.assert_array_equal(out, signal[offset : offset + 120])
        self.assertTrue(ring.refilling)
        ring.pull(out)
        self.assertFalse(out.any())
        self.assertEqual(ring.put(signal[320:]), 400)
        self.assertEqual(ring.put(signal[:2]), 0)
        ring.final = True
        for i in range(4):
            self.assertEqual(ring.pull(out), i < 3)
            np.testing.assert_array_equal(out, signal[240 + i * 120 : 360 + i * 120])
        self.assertEqual(
            (stats.frames, stats.callback_frames, stats.starved_frames), (720, 840, 120)
        )

    def test_short_and_abort(self):
        for mode in ("refill", "continue", "abort"):
            st = DeviceStats()
            r = PlaybackBuffer(16000, AudioOptions(prefill_ms=10, underrun=mode), st)
            r.put(np.ones(180))
            out = np.empty(200, np.float32)
            self.assertEqual(r.pull(out), mode != "abort")
            self.assertEqual(r.failed, mode == "abort")
            self.assertEqual(st.starved_frames, 20)
            self.assertEqual(st.starvations, 1)
            if not r.failed:
                r.put(np.ones(100))
                r.discard()
                self.assertEqual(st.frames + st.discarded_frames, st.enqueued_frames)

    async def test_callback(self):
        class Stop(Exception):
            pass

        class Stream:
            active = False

            def __init__(self, **kwargs):
                self.cb = kwargs["callback"]

            def start(self):
                self.active = True
                self.tick()

            def tick(self):
                try:
                    self.cb(
                        np.zeros((240, 1), np.float32),
                        240,
                        None,
                        SimpleNamespace(output_underflow=False),
                    )
                except Stop:
                    self.active = False

            def stop(self):
                self.active = False

            abort = close = stop

        sd = SimpleNamespace(OutputStream=Stream, CallbackStop=Stop, query_devices=lambda: [])
        c = Config(audio=dict(prefill_ms=40))
        sp = speaker_for(sd, c.capture, c.audio)
        sp.begin_turn()
        await sp.write(PCM(np.ones(100), 24000))
        self.assertFalse(sp.stream.active)
        await sp.finish()
        self.assertEqual((sp.stats.frames, sp.stats.padding_frames), (100, 140))
        sp.begin_turn()
        await sp.write(PCM(np.ones(960), 24000))
        self.assertTrue(sp.stream.active)
        await sp.abort()
        self.assertEqual(sp.stats.discarded_frames, 720)
        self.assertEqual(sp.stats.frames + sp.stats.discarded_frames, sp.stats.enqueued_frames)
        sp.close()

    def test_jitter(self):
        from examples.playback_bench import simulate

        for target, start, silence in ((10, 0, 1440), (80, 40, 960), (120, 140, 0)):
            first, stats = simulate(target)
            self.assertEqual(
                (first, stats.frames, stats.starved_frames), (start, 4800, silence)
            )

    def test_validation(self):
        for kw in [
            dict(prefill_ms=100, buffer_ms=60),
            dict(prefill_ms=40, low_water_ms=40),
            dict(prefill_ms=15, echo="speex"),
            dict(low_water_ms=10),
        ]:
            with self.assertRaises(ValueError):
                AudioOptions(**kw)
