<img src="docs/mark.png" alt="" width="58" align="left">

# S2S

[![Test](https://github.com/romantrnt/s2s/actions/workflows/test.yml/badge.svg)](https://github.com/romantrnt/s2s/actions/workflows/test.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-285678)](pyproject.toml)
[![Documentation](https://img.shields.io/badge/docs-configuration_lab-ad480f)](https://romantrnt.github.io/s2s/#configure)

[**English**](README.md) | [Русский](README.ru.md) | [简体中文](README.zh-CN.md)

Compose speech recognition, optional chat, reply validation and speech synthesis in Python. Start with a local WAV-to-WAV turn, then replace one stage without rebuilding the whole pipeline.

[**Documentation**](https://romantrnt.github.io/s2s/) · [Build a config](https://romantrnt.github.io/s2s/#configure) · [Complete runtime guide](reference/RUNTIME-GUIDE.md)

<a name="your-first-speech-turn"></a>

## Run one local speech turn

Use Linux, Git, **Python 3.11–3.13** and the **`espeak` executable**. On Debian or Ubuntu, install `espeak` and `python3-venv` first.

```sh
git clone https://github.com/romantrnt/s2s.git
cd s2s
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[demo]'
s2s demo -o reply.wav
```

```sh
s2s asr reply.wav
s2s say "Welcome." -o welcome.wav
s2s --metrics file welcome.wav -o out.wav
```

With the default demo configuration, eSpeak says “two three”, PocketSphinx transcribes it, then eSpeak speaks the transcript into `reply.wav`: mono PCM at **24 kHz**. It needs no microphone or API key and runs offline after installation. The compact English recognizer can mishear synthetic voices; this is an audio-path demonstration, not an accuracy benchmark.

<a name="first-sample"></a>

## Follow the first sample

```mermaid
flowchart LR
  Mic[Microphone] --> VAD[Turn detector] --> ASR
  WAV --> ASR
  ASR --> Text
  Text --> Chat[Optional chat] --> Split[Chunker]
  Text --> Split
  Split --> Speak[Normalize and speak]
  Speak --> Convert[Optional RVC] --> Out[Speaker or WAV]
  Speak --> Out
  VAD -. interruption .-> Out
```

Recognition, chat and synthesis are separate choices. Typed text can bypass recognition; `direct=True` also bypasses chat. A `Runtime` owns one output lane and can reuse engines between turns. Streaming output uses bounded queues and cancellation; it is not a single request that must finish before sound can begin.

Validation can check a whole reply or individual chunks. Audio already played cannot be recalled. [Policy example](examples/policy.py) · [streaming loopback without devices](examples/loopback.py) · [cancellation and buffering](docs/acceptance.md).

<a name="compose-a-turn"></a>

## Use the same runtime from Python

```python
import asyncio
from s2s_core import Runtime

async def main():
    with Runtime() as speech:
        audio = await speech.render("Welcome.", direct=True)
        print(audio.rate, len(audio.samples))

asyncio.run(main())
```

This speaks typed text with the installed defaults and returns audio, without ASR or chat. Use `python -m examples.loopback` for synthetic PCM → incremental recognition → output, without opening capture devices. [Python API](https://romantrnt.github.io/s2s/#api).

<a name="choose-a-voice"></a>

## Change a stage deliberately

The [configuration lab](https://romantrnt.github.io/s2s/#configure) produces `local.toml` and matching shell commands. It does not run inference in your browser. Save the file in your checkout, validate it with `s2s -c local.toml check`, then supply the required local model assets.

| What to try | Starting point | Existing evidence |
|---|---|---|
| Small offline speech turn | [PocketSphinx + eSpeak defaults](https://romantrnt.github.io/s2s/#install) | Real CPU round trip; no external model download. |
| Neural recognition and synthesis | [Whisper tiny + Piper Denis](examples/neural.toml) · [setup](https://romantrnt.github.io/s2s/#neural) | CPU inference with Russian synthetic input/output; tiny ASR made word errors. |
| HTTP chat, ASR or validation | [API](examples/api.toml) · [chat policy](examples/chat.toml) | Mock HTTP and contract tests. |
| VoxCPM2, Shtorm or RVC | [Engine guide](reference/RUNTIME-GUIDE.md#choose-a-voice) | Adapter contracts; RVC routing/fallback and worker transport use synthetic fixtures. |

Optional adapters are not a claim that every neural combination, converted voice, microphone or GPU route has been validated. [Required assets and terms](https://romantrnt.github.io/s2s/#engines) · [ownership notice](NOTICE.md).

<a name="measure-and-extend"></a>

## Measure the path you actually run

One recorded Linux CPU run measured **406 ms cold** and **166 ms warm median** from available input PCM to first output PCM. That excludes capture hardware, chat and voice conversion; it is not end-to-end conversational latency.

Run `python examples/benchmark.py` for the synthetic method. For a real configuration, inspect `--metrics`, model warm-up, queue budgets and the playback device separately.

- [Keep workers warm](docs/workers.md): isolated Piper, optional resident conversion and playback buffers.
- [Russian pronunciation](docs/voice.md): language profiles and paired stress modes, with measured CPU examples.
- [Runtime acceptance](docs/acceptance.md): interruption, resampling, limits and queue behaviour.
- [Full runtime guide](reference/RUNTIME-GUIDE.md): every original command, adapter table and extension path.

<a name="walkthrough"></a>

## Watch the walkthrough

[![First Sample](docs/film/first-sample-en.jpg)](https://romantrnt.github.io/s2s/film/?lang=en)

First Sample · 3:50 · synthetic voices. Follow a spoken question to the first reply sample. Noncommercial viewing only.

[First Sample](https://romantrnt.github.io/s2s/film/?lang=en) · [MP4](https://github.com/romantrnt/s2s/releases/download/first-sample-v3/S2S_EN_v3.mp4)

[Contributing](CONTRIBUTING.md) · [Model and dependency terms](NOTICE.md)

Public visibility does not grant an open-source redistribution license. No model weights or voice recordings are included in the source tree.

<details>
<summary>Complete reference index</summary>

<a name="try-a-neural-speech-turn"></a>
[Try a neural speech turn](reference/RUNTIME-GUIDE.md#try-a-neural-speech-turn)

</details>
