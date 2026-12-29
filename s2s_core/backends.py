"""Model imports are deferred until their route is used."""

import json
import os
import subprocess
import tempfile
import threading
from pathlib import Path

import httpx
import numpy as np

from .audio import PCM
from .diagnostics import Transcript, whisper_result


def local(path):
    item = Path(path).expanduser().resolve(strict=True)
    return str(item)


class Recognizer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model = None
        self.lock = threading.Lock()

    def __call__(self, audio):
        return self.detailed(audio).text

    def detailed(self, audio):
        cfg = self.cfg
        with self.lock:
            audio = audio.at(16000)
            if cfg.engine == "sphinx":
                from pocketsphinx import Decoder

                if self.model is None:
                    self.model = Decoder(samprate=16000, loglevel="ERROR")
                self.model.start_utt()
                try:
                    self.model.process_raw(audio.raw(), False, True)
                finally:
                    self.model.end_utt()
                result = self.model.hyp()
                return Transcript(result.hypstr if result else "")
            from faster_whisper import WhisperModel

            if self.model is None:
                self.model = WhisperModel(
                    local(cfg.model),
                    device=cfg.device,
                    compute_type=cfg.compute,
                    cpu_threads=cfg.cpu_threads,
                    device_index=cfg.device_index,
                    local_files_only=True,
                )
            parts, _ = self.model.transcribe(
                audio.samples,
                language=None if cfg.language == "auto" else cfg.language,
                beam_size=cfg.beam,
                condition_on_previous_text=cfg.previous_text,
                vad_filter=cfg.vad_filter,
            )
            return whisper_result(parts)


class ServiceClient:
    def __init__(self, cfg):
        self.cfg = cfg

    def client(self):
        key = os.getenv("S2S_API_KEY")
        headers = {"Authorization": "Bearer " + key} if key else {}
        return httpx.AsyncClient(
            base_url=str(self.cfg.base).rstrip("/") + "/",
            headers=headers,
            timeout=self.cfg.timeout,
            trust_env=False,
        )

    async def recognize(self, audio, asr):
        data = {"model": asr.model}
        if asr.language != "auto":
            data["language"] = asr.language
        async with self.client() as client:
            response = await client.post(
                "audio/transcriptions",
                data=data,
                files={"file": ("input.wav", audio.wav(), "audio/wav")},
            )
            response.raise_for_status()
            return response.json()["text"].strip()

    async def complete(self, text):
        messages = [{"role": "user", "content": text}]
        if self.cfg.prompt:
            messages.insert(0, {"role": "system", "content": self.cfg.prompt})
        payload = dict(model=self.cfg.model, messages=messages, stream=True, max_tokens=2048)
        async with self.client() as client:
            async with client.stream("POST", "chat/completions", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    item = line[5:].strip()
                    if item == "[DONE]":
                        return
                    choices = json.loads(item)["choices"]
                    if not choices:
                        continue
                    choice = choices[0]
                    delta = choice["delta"].get("content")
                    if delta:
                        yield delta
                    if choice.get("finish_reason") == "stop":
                        return
                raise RuntimeError("chat stream ended unexpectedly")

    async def approve(self, text):
        messages = [
            {
                "role": "system",
                "content": "Only allow plain spoken prose. Reject markup, URLs and code. Return exactly ALLOW or DENY.",
            },
            {"role": "user", "content": text},
        ]
        async with self.client() as client:
            response = await client.post(
                "chat/completions",
                json=dict(
                    model=self.cfg.judge_model or self.cfg.model,
                    messages=messages,
                    stream=False,
                    max_tokens=8,
                ),
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip() == "ALLOW"


def espeak(text, voice="en-us", speed=145):
    with tempfile.TemporaryDirectory() as root:
        path = str(Path(root) / "output.wav")
        subprocess.run(
            ["espeak", "-v", voice, "-s", str(speed), "-w", path, "--stdin"],
            input=text.encode(),
            check=True,
            timeout=20,
            stderr=subprocess.PIPE,
        )
        return PCM.read(path)


class Synthesizer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model = None

    def __call__(self, text):
        cfg = self.cfg
        if cfg.engine == "espeak":
            yield espeak(text, cfg.voice, cfg.speed)
        elif cfg.engine == "piper":
            from piper import PiperVoice

            if self.model is None:
                self.model = PiperVoice.load(local(cfg.model), use_cuda=cfg.device == "cuda")
            kwargs = {}
            if cfg.piper_length != 1 or cfg.piper_speaker is not None:
                from piper import SynthesisConfig

                kwargs["syn_config"] = SynthesisConfig(
                    length_scale=cfg.piper_length, speaker_id=cfg.piper_speaker
                )
            for part in self.model.synthesize(text, **kwargs):
                yield PCM(part.audio_float_array, part.sample_rate)
        else:
            from voxcpm import VoxCPM

            if self.model is None:
                self.model = VoxCPM.from_pretrained(
                    local(cfg.model),
                    device=cfg.device,
                    load_denoiser=False,
                    local_files_only=True,
                    optimize=False,
                )
            rate = self.model.tts_model.sample_rate
            if rate != 48000:
                raise ValueError("expected VoxCPM2 at 48 kHz")
            pending = []
            size = 0
            threshold = int(rate * cfg.vox_first_ms / 1000)
            for block in self.model.generate_streaming(
                text=text,
                normalize=False,
                max_len=300,
                retry_badcase=False,
                inference_timesteps=cfg.vox_steps,
                cfg_value=cfg.vox_guidance,
            ):
                block = np.asarray(block).reshape(-1)
                pending.append(block)
                size += len(block)
                if size >= threshold:
                    yield PCM(np.concatenate(pending), rate)
                    pending = []
                    size = 0
                    threshold = int(rate * cfg.vox_next_ms / 1000)
            if size:
                yield PCM(np.concatenate(pending), rate)


def convert(audio, cfg):
    """Run the legacy stack outside the host interpreter, on generated audio only."""
    script = Path(__file__).with_name("rvc_worker.py")
    with tempfile.TemporaryDirectory() as root:
        src = Path(root) / "source.wav"
        dst = Path(root) / "converted.wav"
        src.write_bytes(audio.wav())
        args = [
            str(Path(cfg.python).absolute()),
            "-I",
            str(script),
            local(cfg.model),
            local(cfg.index) if cfg.index else "",
            cfg.device,
            str(cfg.pitch),
            str(cfg.index_rate),
            str(src),
            str(dst),
        ]
        subprocess.run(
            args,
            cwd=root,
            check=True,
            timeout=90,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return PCM.read(str(dst))
