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
    confirm_ms: int = Field(192, ge=32, le=1500)
    silence_ms: int = Field(480, ge=64, le=3000)
    limit_ms: int = Field(12000, ge=512, le=60000)
    barge_in: bool = True
    backlog: int = Field(32, ge=2, le=128)

    @model_validator(mode="after")
    def check(self):
        if self.sustain > self.onset or self.confirm_ms > self.limit_ms:
            raise ValueError("invalid VAD hysteresis or duration")
        return self


class Recognition(Settings):
    engine: Literal["sphinx", "whisper", "api"] = "sphinx"
    language: Name = "en"
    model: Name = "tiny.en"
    beam: int = Field(1, ge=1, le=10)
    device: Literal["cpu", "cuda"] = "cpu"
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


class Speech(Settings):
    engine: Literal["espeak", "piper", "vox", "shtorm"] = "espeak"
    model: str = ""
    device: Literal["cpu", "cuda"] = "cpu"
    voice: Name = "en-us"
    speed: int = Field(145, ge=80, le=400)
    accent_dir: str = ""
    numbers_ru: bool = False
    lexicon: dict[str, str] = {}

    @model_validator(mode="after")
    def check(self):
        if self.engine != "espeak" and not self.model:
            raise ValueError("set speech.model to a local path")
        return self


class Conversion(Settings):
    enabled: bool = False
    python: Name = "models/rvc/bin/python"
    model: Name = "models/voice.pth"
    index: str = ""
    device: Name = "cpu:0"
    pitch: int = Field(0, ge=-24, le=24)
    index_rate: float = Field(0.5, ge=0, le=1)
    fallback: bool = False


class Boundaries(Settings):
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
    rvc: Conversion = Conversion()
    chunks: Boundaries = Boundaries()
    queue: int = Field(2, ge=1, le=8)
    deadline: float = Field(120, ge=1, le=600)
    max_chars: int = Field(4096, ge=32, le=16384)

    @classmethod
    def load(cls, path=None):
        data = tomllib.loads(Path(path).read_text(encoding="utf8")) if path else {}
        if "S2S_RVC" in os.environ:
            data.setdefault("rvc", {})["enabled"] = os.environ["S2S_RVC"]
        return cls.model_validate(data)
