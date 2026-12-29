import sys
import types
import unittest
from unittest.mock import patch

import httpx
import numpy as np

from s2s_core import PCM, Config, Runtime
from s2s_core.backends import Recognizer, Synthesizer


class Contracts(unittest.IsolatedAsyncioTestCase):
    async def test_services(self):
        def fake(request):
            if request.url.path.endswith("transcriptions"):
                self.assertIn(b"RIFF", request.content)
                return httpx.Response(200, json={"text": "heard"})
            if b'"stream":true' in request.content:
                return httpx.Response(
                    200, text='data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n'
                )
            return httpx.Response(200, json={"choices": [{"message": {"content": "ALLOW"}}]})

        tone = PCM(np.zeros(512), 16000)
        with Runtime(
            Config(asr=dict(engine="api"), service=dict(chat=True, validator="full")),
            voice=lambda t: [tone],
        ) as r:
            r.api.client = lambda: httpx.AsyncClient(
                base_url="https://example.org/v1/", transport=httpx.MockTransport(fake)
            )
            self.assertEqual((await r.render(tone)).rate, 24000)

    def test_piper(self):
        class Piper:
            @staticmethod
            def load(path, use_cuda):
                return Piper()

            def synthesize(self, text):
                yield types.SimpleNamespace(audio_float_array=np.zeros(200), sample_rate=22050)

        with patch.dict(sys.modules, {"piper": types.SimpleNamespace(PiperVoice=Piper)}):
            engine = Synthesizer(Config(speech=dict(engine="piper", model=__file__)).speech)
            self.assertEqual(next(engine("hello")).rate, 22050)

    def test_vox(self):
        class Vox:
            tts_model = types.SimpleNamespace(sample_rate=48000)

            @staticmethod
            def from_pretrained(path, **kwargs):
                return Vox()

            def generate_streaming(self, **kwargs):
                yield from [np.zeros(9600)] * 3

        with patch.dict(sys.modules, {"voxcpm": types.SimpleNamespace(VoxCPM=Vox)}):
            for name in ("vox", "shtorm"):
                engine = Synthesizer(Config(speech=dict(engine=name, model=".")).speech)
                self.assertEqual([len(x.samples) for x in engine("test")], [19200, 9600])

    def test_whisper(self):
        class Whisper:
            def __init__(self, *args, **kwargs):
                pass

            def transcribe(self, audio, **kwargs):
                return [types.SimpleNamespace(text=" hello")], None

        with patch.dict(
            sys.modules, {"faster_whisper": types.SimpleNamespace(WhisperModel=Whisper)}
        ):
            asr = Recognizer(Config(asr=dict(engine="whisper", model=".")).asr)
            self.assertEqual(asr(PCM(np.zeros(512), 16000)), "hello")
