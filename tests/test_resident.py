import asyncio
import os
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from shutil import which
from unittest.mock import patch

import numpy as np

from s2s_core import PCM, Config, Normalizer, Runtime
from s2s_core.config import Conversion, Profile, Speech
from s2s_core.resident import Resident, WorkerError

FIXTURE = Path(__file__).with_name("synthetic_worker.py").resolve()


class Owned(unittest.IsolatedAsyncioTestCase):
    def test_failures(self):
        w = Resident(Speech(worker_timeout=0.3), "speech", script=FIXTURE)
        self.addCleanup(w.close)
        for case, exc in [("bad", WorkerError), ("exit", WorkerError), ("hang", TimeoutError)]:
            with self.assertRaises(exc):
                list(w(case))
            self.assertIsNone(w.child)
            self.assertIsNone(w.root)
        blocks = w("ok")
        next(blocks)
        first = w.child
        with self.assertRaises(WorkerError):
            list(w("second"))
        blocks.close()
        self.assertIsNotNone(first.poll())
        self.assertEqual(len(list(w("ok"))), 2)
        current = w.child
        w.close()
        w.close()
        self.assertIsNotNone(current.poll())
        with self.assertRaises(WorkerError):
            list(w("closed"))

    async def test_cancel_restarts(self):
        with Runtime(Config(speech=dict(resident=True))) as r:
            w = r.speech_worker
            w.script = FIXTURE
            job = asyncio.create_task(r.render("hang"))
            async with asyncio.timeout(5):
                while not w.requests:
                    await asyncio.sleep(0.01)
                child = w.child
                r.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await job
                out = await r.render("ok")
                self.assertGreater(len(out.samples), 0)
                self.assertIsNotNone(child.poll())
                self.assertEqual(w.starts, 2)

    async def test_startup_error_releases_files(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            worker = Path(tmp) / "stall.py"
            worker.write_text("import time; time.sleep(30)")
            w = Resident(Speech(startup_timeout=0.15), "speech", script=worker)
            with self.assertRaises(TimeoutError):
                await asyncio.to_thread(list, w("hello"))
            self.assertIsNone(w.child)
            self.assertIsNone(w.root)
            w.script = FIXTURE
            self.assertEqual(len(await asyncio.to_thread(list, w("next"))), 2)
            w.close()

    async def test_conversion_protocol(self):
        opts = Conversion(
            model=str(FIXTURE), python=sys.executable, resident=True, enabled=True
        )
        tone = PCM(np.full(640, 0.125, dtype=np.float32), 16000)
        with (
            patch.dict(os.environ, {"S2S_API_KEY": "must-stay-in-parent"}),
            Runtime(
                Config(rvc=opts, capture=dict(output_rate=16000), audio=dict(attack_ms=0)),
                voice=lambda text: [tone],
            ) as r,
        ):
            w = r.rvc_worker
            w.script = FIXTURE
            await r.warmup()
            process = w.child
            for _ in range(2):
                audio = await r.render("hello")
                np.testing.assert_allclose(audio.samples, tone.samples, atol=1 / 32768)
                self.assertIs(w.child, process)
            self.assertEqual((w.requests, w.starts), (3, 1))
            self.assertFalse(list(Path(w.root.name).glob("**/*.wav")))
        self.assertIsNotNone(process.poll())

    @unittest.skipUnless(which("espeak"), "eSpeak")
    async def test_real_process(self):
        with Runtime(Config(speech=dict(resident=True))) as r:
            await r.warmup()
            child = r.speech_worker.child
            audio = await r.render("First sentence.")
            self.assertGreater(len(audio.samples), 100)
            self.assertIs(child, r.speech_worker.child)
        self.assertIsNotNone(child.poll())


@unittest.skipUnless(find_spec("pymorphy3"), "optional morphology")
class Counted(unittest.TestCase):
    def test_counted(self):
        n = Normalizer(Speech(lexicon={"книга": "кн+ига"}), Profile(counted_ru=True))
        self.addCleanup(n.close)
        for phrase, reading in [
            ("2 книга", "2 кн+ига"),
            ("0 яблоко", "ноль яблок"),
            ("1 окно", "одно окно"),
            ("2 окна", "два окна"),
            ("11 тетрадь", "одиннадцать тетрадей"),
            ("21 лампа", "двадцать одна лампа"),
            ("22 лампа", "двадцать две лампы"),
            ("до 23 лампа", "до двадцати трёх ламп"),
            ("к 2 стол", "к двум столам"),
            ("через 1 минуту", "через одну минуту"),
            ("о 4 письмо", "о четырёх письмах"),
            ("между 5 стол", "между пятью столами"),
        ]:
            self.assertEqual(n(phrase), reading)
        for raw in [
            "2 кошка",
            "21 маш+ина",
            "21 маши́на",
            "6 CPU",
            "007 лампа",
            "1.2 окна",
            "2026-01-01 окно",
            "1/2 окно",
            "на 2 окна",
            "3 метра-слова",
            "{{2 лампа}}",
            "<tag x='3 лампа'>",
        ]:
            self.assertEqual(n(raw), raw)
