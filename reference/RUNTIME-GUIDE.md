**Complete reference.** Worked examples, technical details, evidence and limitations. [Start with the overview](../README.md). Commands run from the repository root.

---

<img src="../docs/mark.png" alt="" width="58" align="left">

# S2S

[![Test](https://github.com/romantrnt/s2s/actions/workflows/test.yml/badge.svg)](https://github.com/romantrnt/s2s/actions/workflows/test.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-285678)](../pyproject.toml)
[![Documentation](https://img.shields.io/badge/docs-configuration_lab-ad480f)](https://romantrnt.github.io/s2s/#configure)

**English** · [Русский](../README.ru.md) · [简体中文](../README.zh-CN.md)

**Build a speech-to-speech pipeline in Python.** Transcribe a WAV, speak typed text, or connect microphone input to a streaming chat model. Keep the recognizer, replace the voice, and switch conversion on or off with one environment variable.

[![Watch in English — First Sample](../docs/film/first-sample-en.jpg)](https://romantrnt.github.io/s2s/film/?lang=en)

**[▶ First Sample](https://romantrnt.github.io/s2s/film/?lang=en)** · 3:50 · 1080p · [Download MP4 (65.7 MiB)](https://github.com/romantrnt/s2s/releases/download/first-sample-v3/S2S_EN_v3.mp4)

Follow a spoken question from the microphone to the first sample of the reply. Synthetic voices. For noncommercial viewing only.

[Documentation](https://romantrnt.github.io/s2s/) · [Build a config](https://romantrnt.github.io/s2s/#configure) · [Examples](../examples) · [Python API](https://romantrnt.github.io/s2s/#api) · [Benchmarks](https://romantrnt.github.io/s2s/#timing)

Use [streaming PCM, language profiles and paired stress models](../docs/voice.md) independently or in one runtime. Russian word stress based on [Accentik by TeraSpace](https://huggingface.co/TeraSpace/accentik).

## Your first speech turn

Use Linux with Git, Python 3.11–3.13 and the `espeak` command. On Debian or Ubuntu, install `espeak` and `python3-venv` first.

```bash
git clone https://github.com/romantrnt/s2s.git
cd s2s
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[demo]'
s2s demo -o reply.wav
```

The demo generates synthetic speech, decodes it with PocketSphinx and speaks the recognized words into a 24 kHz mono WAV. It runs offline after installation. No microphone or API key is needed. The compact English decoder can mishear synthetic voices.

```bash
s2s asr reply.wav                         # transcription only
s2s say "Welcome." -o welcome.wav         # bypass ASR and chat
s2s --metrics file welcome.wav -o out.wav
```

## Compose a turn

```python
import asyncio
from s2s_core import Runtime

async def main():
    with Runtime(observe=print) as speech:
        audio = await speech.render("Welcome.", direct=True)
        print(audio.rate, len(audio.samples))

asyncio.run(main())
```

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

A validator can approve the entire reply before synthesis or each chunk as it arrives. [Try a custom policy](../examples/policy.py) or a [compatible chat endpoint](../examples/chat.toml). Audio cannot be recalled after playback.

## Choose a voice

Install the extra, then supply the [required local assets](https://romantrnt.github.io/s2s/#engines). The following commands assume the Spanish Piper voice and a configured RVC environment for the second command.

```bash
python -m pip install '.[piper]'
s2s -c examples/piper.toml say "Buen día." -o base.wav
S2S_RVC=1 s2s -c examples/piper.toml say "Buen día." -o converted.wav
```

| Route | Install extra | Preset | Evidence |
|---|---|---|---|
| PocketSphinx and eSpeak | `demo` | Defaults | Real CPU speech round trip |
| Faster Whisper | `whisper` | [Spanish](../examples/piper.toml) · [Russian](../examples/neural.toml) | CPU inference with multilingual tiny, Russian input |
| Compatible ASR, chat and judge | Base | [API](../examples/api.toml) · [Judge](../examples/chat.toml) | HTTP mock |
| Piper | `piper` | [Base](../examples/piper.toml) · [RVC](../examples/piper-rvc.toml) | CPU inference with Denis medium, Russian output |
| VoxCPM2 | `vox` | [Base](../examples/vox.toml) · [RVC](../examples/vox-rvc.toml) | Adapter contract test |
| Shtorm-VoxCPM2-RU | `vox,ru` | [Base](../examples/shtorm.toml) · [RVC](../examples/shtorm-rvc.toml) | Adapter contract test |
| RVC v2 | [Separate interpreter](https://romantrnt.github.io/s2s/#conversion) | `S2S_RVC=1` | Experimental, routing and fallback tested |
| PortAudio with energy or Silero VAD | `live`, optional `vad` | [Capture](../examples/live.toml) | Synthetic endpoint and selection tests |

For microphone input use `s2s devices`, then `s2s -c examples/live.toml listen` for one transcript or `mic` for ongoing turns. Use a headset, capture only with consent and review any configured API destinations. Live hardware, GPU throughput, converted voices and other neural model combinations remain unverified.

## Try a neural speech turn

The [CPU walkthrough](https://romantrnt.github.io/s2s/#neural) uses Piper Denis to generate Russian speech, Faster Whisper tiny to transcribe it and Piper to speak the result. The [opt-in check](../examples/neural.py) also exercises incremental text, cancellation and the next turn. Supply the two local models first.

```bash
python -m pip install '.[piper,whisper]'
python examples/neural.py
```

This checks the audio path. The tiny recognizer made word errors on the synthetic input.

For Russian stress, [compare all five CPU modes](../docs/voice.md#measurements) or run `python -m examples.stress_quality examples/stress.toml --test` after setting up the local models. Paired mode defaults to Balanced. Choose Conservative for strict agreement.

## Measure and extend

[Keep models warm and tune playback](../docs/workers.md) with an [isolated Piper process](../examples/resident.toml), optional resident conversion, callback buffer controls and Russian noun inflection. Piper was tested with Denis on CPU. RVC transport uses a synthetic test fixture.

[Runtime checks and tuning](../docs/acceptance.md) cover interruption thresholds, word limits, resampling and queue budgets. Try `python -m examples.processing_bench` with synthetic signals or `s2s inspect output.wav` for signal statistics.

Run `python examples/benchmark.py` for one cold and five warm synthetic turns. One Linux CPU run measured **406 ms cold and 166 ms warm median** from available input PCM to first output PCM, excluding hardware, chat and conversion. [Method and caveats](https://romantrnt.github.io/s2s/#timing).

Use `s2s schema` for JSON Schema and `s2s -c local.toml check` to validate settings. See [Contributing](../CONTRIBUTING.md) and [ownership and model terms](../NOTICE.md). No model weights or voice recordings are included.
