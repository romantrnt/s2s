import os
import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

Name = Annotated[str, Field(min_length=1, max_length=256)]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Capture(Settings):
    input_device: str | int | None = None
    output_device: str | int | None = None
    channel: int = Field(0, ge=0, le=31)
    input_rate: int = Field(16000, ge=8000, le=96000)
    output_rate: int = Field(24000, ge=8000, le=96000)
    vad: Literal["energy", "silero"] = "energy"
    onset: float = Field(0.35, gt=0, le=1)
    sustain: float = Field(0.2, gt=0, le=1)
    preroll_ms: int = Field(320, ge=0, le=1500)
    onset_gap_ms: int | None = Field(None, ge=0, le=1000)
    confirm_ms: int = Field(192, ge=32, le=1500)
    silence_ms: int = Field(480, ge=64, le=3000)
    limit_ms: int = Field(12000, ge=512, le=60000)
    barge_confirm_ms: int = Field(0, ge=0, le=1500)
    barge_min_rms: float = Field(0, ge=0, le=1)
    barge_onset: float = Field(0.55, gt=0, le=1)
    barge_sustain: float = Field(0.32, gt=0, le=1)
    barge_in: bool = True
    backlog: int = Field(32, ge=2, le=128)

    @model_validator(mode="after")
    def check(self):
        if (
            self.sustain > self.onset
            or self.barge_sustain > self.barge_onset
            or max(self.confirm_ms, self.barge_confirm_ms) > self.limit_ms
        ):
            raise ValueError("invalid VAD hysteresis or duration")
        return self


class Recognition(Settings):
    engine: Literal["sphinx", "whisper", "api"] = "sphinx"
    language: Name = "en"
    model: Name = "tiny.en"
    beam: int = Field(1, ge=1, le=10)
    device: Literal["cpu", "cuda"] = "cpu"
    cpu_threads: int = Field(0, ge=0, le=128)
    device_index: int = Field(0, ge=0, le=63)
    vad_filter: bool = False
    previous_text: bool = False
    compute: Name = "int8"

    @model_validator(mode="after")
    def check(self):
        if self.engine == "sphinx" and self.language != "en":
            raise ValueError("bundled PocketSphinx supports English")
        return self


class Service(Settings):
    base: HttpUrl = "http://127.0.0.1:8080/v1"
    model: Name = "local"
    prompt: str = Field("", max_length=4096)
    chat: bool = False
    validator: Literal["off", "chunk", "full"] = "off"
    judge_model: Name | None = None
    timeout: float = Field(30, gt=0, le=300)
    model_config = ConfigDict(validate_default=True)

    @model_validator(mode="after")
    def check(self):
        if self.base.username or self.base.password or self.base.query or self.base.fragment:
            raise ValueError("use S2S_API_KEY for authentication")
        if self.base.scheme != "https" and self.base.host not in (
            "localhost",
            "127.0.0.1",
            "[::1]",
        ):
            raise ValueError("remote APIs require HTTPS")
        return self


class Stress(Settings):
    strategy: Literal["conservative", "balanced", "coverage"] = "balanced"
    worker: Literal["thread", "process"] = "thread"
    mode: Literal["off", "ruaccent", "accentik", "paired"] = "off"
    ru_dir: str = ""
    graph: str = ""
    tokenizer: str = ""
    first_ms: int = Field(50, ge=1, le=2000)
    later_ms: int = Field(80, ge=1, le=2000)
    fallback: Literal["abstain", "ruaccent", "error"] = "abstain"
    cache: int = Field(0, ge=0, le=256)
    accentik_floor: float = Field(0.95, ge=0, le=1)
    style: Literal["plus", "acute"] = "plus"

    @model_validator(mode="after")
    def check(self):
        if self.mode in ("paired", "ruaccent") and not self.ru_dir:
            raise ValueError("set stress.ru_dir to the RUAccent v2 weights directory")
        if self.mode in ("paired", "accentik") and not (self.graph and self.tokenizer):
            raise ValueError("set stress.graph and stress.tokenizer for Accentik")
        if self.fallback == "ruaccent" and self.mode != "paired":
            raise ValueError("RUAccent fallback requires paired mode")
        return self


class ContextRule(Settings):
    word: Name
    reading: Name
    before: str = ""
    after: str = ""

    @model_validator(mode="after")
    def check(self):
        if not self.before and not self.after:
            raise ValueError("a context rule needs a neighboring word")
        if (
            self.reading.replace("+", "").replace("\u0301", "").casefold()
            != self.word.casefold()
        ):
            raise ValueError("reading may add stress only")
        return self


class Profile(Settings):
    abbreviations: dict[Name, Name] = {}
    pronunciations: dict[Name, Name] = {}
    homographs: list[ContextRule] = Field(default_factory=list, max_length=256)
    counted_ru: bool = False
    units_ru: bool = False
    clock_ru: bool = False
    dates_ru: bool = False
    protect_markup: bool = True


class AudioOptions(Settings):
    prefill_ms: int = Field(0, ge=0, le=2000)
    low_water_ms: int = Field(0, ge=0, le=1999)
    buffer_ms: int = Field(480, ge=20, le=2000)
    underrun: Literal["refill", "continue", "abort"] = "refill"
    streaming_resample: bool = False
    pcm_block_ms: int = Field(0, ge=0, le=2000)
    overlap_ms: int = Field(0, ge=0, le=20)

    @model_validator(mode="after")
    def compatible_edges(self):
        if self.prefill_ms and (
            self.prefill_ms < 10
            or self.prefill_ms > self.buffer_ms
            or self.low_water_ms >= self.prefill_ms
            or self.echo != "off"
        ):
            raise ValueError(
                "require 10 <= prefill_ms <= buffer_ms, low_water_ms below prefill, echo off"
            )
        if self.low_water_ms and (not self.prefill_ms or self.underrun != "refill"):
            raise ValueError("low watermark requires prefill with refill")
        if self.overlap_ms and (self.release_ms or self.silence_ms):
            raise ValueError("choose overlap or release/silence")
        return self

    target_rms_db: float | None = Field(None, ge=-50, le=-6)
    gain: float = Field(1, gt=0, le=1)
    attack_ms: float = Field(0.5, ge=0, le=20)
    release_ms: float = Field(0, ge=0, le=20)
    silence_ms: int = Field(0, ge=0, le=500)
    noise_ratio: float = Field(0, ge=0, le=10)
    min_rms: float = Field(0, ge=0, le=1)
    echo: Literal["off", "speex"] = "off"
    echo_delay_ms: int = Field(0, ge=0, le=300)
    restart_limit: int = Field(0, ge=0, le=3)
    transcript_windows: int = Field(0, ge=0, le=32)
    tts_cache_seconds: int = Field(0, ge=0, le=120)
    tts_cache_items: int = Field(8, ge=1, le=64)


class WorkerSettings(Settings):
    resident: bool = False
    startup_timeout: float = Field(120, ge=0.1, le=600)
    worker_timeout: float = Field(90, ge=0.05, le=600)


class Speech(WorkerSettings):
    engine: Literal["espeak", "piper", "vox", "shtorm"] = "espeak"
    model: str = ""
    device: Literal["cpu", "cuda"] = "cpu"
    voice: Name = "en-us"
    speed: int = Field(145, ge=80, le=400)
    piper_length: float = Field(1, ge=0.5, le=2)
    piper_speaker: int | None = Field(None, ge=0)
    vox_steps: int = Field(10, ge=1, le=50)
    vox_guidance: float = Field(2, gt=0, le=8)
    vox_first_ms: int = Field(400, ge=40, le=2000)
    vox_next_ms: int = Field(320, ge=40, le=2000)
    accent_dir: str = ""
    numbers_ru: bool = False
    lexicon: dict[Name, Name] = Field(default_factory=dict, max_length=4096)

    @model_validator(mode="after")
    def check(self):
        if self.engine != "espeak" and not self.model:
            raise ValueError("set speech.model to a local path")
        return self


class Conversion(WorkerSettings):
    enabled: bool = False
    python: Name = "models/rvc/bin/python"
    model: Name = "models/voice.pth"
    index: str = ""
    device: Name = "cpu:0"
    pitch: int = Field(0, ge=-24, le=24)
    index_rate: float = Field(0.5, ge=0, le=1)
    fallback: bool = False


class Boundaries(Settings):
    first_words: int = Field(0, ge=0, le=200)
    later_words: int = Field(0, ge=0, le=200)
    pause_ms: int = Field(0, ge=0, le=5000)
    first: int = Field(120, ge=16, le=2000)
    target: int = Field(240, ge=16, le=2000)
    sentences: int = Field(2, ge=1, le=3)
    merge_opener: bool = True
    maximum: int = Field(600, ge=32, le=2000)

    @model_validator(mode="after")
    def check(self):
        if max(self.target, self.first) > self.maximum:
            raise ValueError("chunk targets exceed maximum")
        return self


class Config(Settings):
    capture: Capture = Capture()
    asr: Recognition = Recognition()
    service: Service = Service()
    speech: Speech = Speech()
    stress: Stress = Stress()
    profile: Profile = Profile()
    audio: AudioOptions = AudioOptions()
    rvc: Conversion = Conversion()
    chunks: Boundaries = Boundaries()
    queue: int = Field(2, ge=1, le=8)
    deadline: float = Field(120, ge=1, le=600)
    max_chars: int = Field(4096, ge=32, le=16384)

    @model_validator(mode="after")
    def compatible(self):
        if self.stress.mode != "off" and self.speech.accent_dir:
            raise ValueError("use stress or speech.accent_dir, not both")
        if self.audio.echo == "speex" and (
            self.capture.input_rate != 16000 or self.capture.output_rate != 16000
        ):
            raise ValueError("Speex requires 16000 Hz input and output")
        if self.audio.transcript_windows and self.asr.engine == "api":
            raise ValueError("partial transcripts require local recognition")
        return self

    @classmethod
    def load(cls, path=None):
        data = tomllib.loads(Path(path).read_text(encoding="utf8")) if path else {}
        if "S2S_RVC" in os.environ:
            data.setdefault("rvc", {})["enabled"] = os.environ["S2S_RVC"]
        return cls.model_validate(data)
