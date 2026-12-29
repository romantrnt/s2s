# Long-running speech and playback

[Complete Piper preset](../examples/resident.toml) · [Tuning guide](acceptance.md) · [Configuration schema](schema.json)

## Keep a model loaded

One Runtime already reuses Piper and Vox objects in its synthesis thread. For a separate process with a cancellable inference deadline, enable `speech.resident`. For conversion, `rvc.resident` keeps the older interpreter and model loaded across complete phrases. Each switch defaults to false. The conversion switch only applies with RVC enabled. Use one Runtime for the lifetime of the conversation. Starting a new CLI invocation starts a fresh session.

With the [Denis model and matching JSON](https://romantrnt.github.io/s2s/#neural) in place, run from the checkout on Linux. This example does not need Whisper.

```sh
python -m pip install '.[piper]' 'piper-tts>=1.5,<2'
s2s -c examples/resident.toml check
python -m examples.resident examples/resident.toml
s2s -c examples/resident.toml --warmup --metrics say "Доброе утро." -o local.wav
```

For typed turns that share a worker, install `.[live]` and PortAudio and run `s2s -c examples/resident.toml --warmup interactive` with a suitable speaker. Use `S2S_RVC=1` only after completing the [separate RVC setup](https://romantrnt.github.io/s2s/#conversion) and configuring a trusted checkpoint for which you have permission. The preset leaves retrieval off and conversion disabled. Label synthesized audio accordingly.

```python
import asyncio
from s2s_core import Config, Runtime

async def main():
    with Runtime(Config.load("examples/resident.toml")) as runtime:
        await runtime.warmup("Доброе утро.")
        for text in ("Первый пример.", "Второй пример."):
            pcm = await runtime.render(text, direct=True)
            print(len(pcm.samples), pcm.rate)
        print(runtime.speech_worker.starts, runtime.speech_worker.requests)

if __name__ == "__main__":
    asyncio.run(main())
```

### Lifetime and failure behavior

- Each selected built-in provider gets one child and one in-flight request. The existing voice lane serializes synthesis and conversion. A busy child rejects a second direct job. Upstream text and PCM queues still apply backpressure. A custom voice or converter remains application-owned.
- Startup uses the current interpreter for TTS and `rvc.python` for conversion. The parent passes a subset of environment variables, local paths and provider settings. The protocol uses typed, size-limited binary frames, request identifiers and a JSON handshake. The child has a temporary working directory. RVC reads and writes temporary PCM16 WAV files there. TTS returns mono float32 frames with a sample rate. No network service is started.
- `startup_timeout` defaults to 120 seconds per provider handshake. `worker_timeout` defaults to 90 seconds per request, excluding time spent waiting for the caller to consume a yielded block. Lazy model loading may occur in the first request. The outer Runtime deadline also applies. Warmup exercises actual synthesis and any enabled resident conversion, with no microphone or playback. Keep phrase caching disabled for inference timing.
- Cancellation retires an active child. An idle child can be reused. After a failed request, the next request starts a replacement. No partially delivered phrase is retried. Explicit `rvc.fallback` can expose the unconverted voice. Normal shutdown closes owned processes. Do not share worker objects between runtimes.
- Process isolation is for lifetime and dependency management. It provides no security sandbox for checkpoints or their code. Use trusted local models and interpreters. A process failure can leave external libraries or their own subprocesses in an unknown state.

### CPU evidence

A Linux CPU run used Python 3.13, Piper 1.9.3, Denis medium at 22,050 Hz and 24,000 Hz output with 40 ms queue blocks. The [model card](https://huggingface.co/rhasspy/piper-voices/blob/b35e8d70c72a6e090b48d2886a80bce91d8a9593/ru/ru_RU/denis/medium/MODEL_CARD) identifies CC0 training data. The ONNX SHA-256 was `879bc365cb14d1380e3f5ed6044162ccf54c99f6161871569b7f830aec3ce841`.

One warmup plus five identical direct utterances used **one child, six requests** with phrase caching off. Warmup took 709 ms. First in-memory PCM took 77.43, 78.40, 62.04, 63.32 and 60.66 ms (median 63.32 ms). A separate interrupted inference reaped that child and the next request succeeded in a second process. These are observations on one machine. They exclude device playback and do not establish a speedup over an in-process model.

RVC tests use the same framed child and temporary WAV path with a synthetic copy operation replacing the converter. They establish lifecycle and signal transport only. No RVC weights, retrieval quality, pitch transfer or speaker similarity were evaluated. Real VoxCPM2 and Shtorm process inference also remain unverified.

## Callback playback

The default `audio.prefill_ms = 0` retains blocking PortAudio writes. A positive value selects an optional sounddevice OutputStream callback and a fixed mono float32 ring for `mic` and `interactive`. WAV and in-memory output ignore prefill. Keep Speex echo cancellation off in this mode because it currently depends on the blocking speaker's reference clock.

```toml
[audio]
prefill_ms = 80
low_water_ms = 10
buffer_ms = 480
underrun = "refill"
```

- The producer waits for free capacity. Playback starts at the prefill threshold or when the turn finishes with less audio. The consumer requests approximately 10 ms at a time. Choose a threshold from 10 ms through the ring capacity (maximum 2 seconds).
- With `refill`, the consumer holds remaining audio when occupancy falls to or below the low watermark. It emits silence until prefill is restored or the producer ends. Set `low_water_ms` below prefill. With `continue`, consume whatever arrives and zero-fill the shortfall. With `abort`, a short read fails the turn. The latter two modes require a zero low watermark.
- On normal drain the last callback may require padding. Cancellation discards the queued tail. A callback can already have handed frames to the host. `DeviceStats` distinguishes content, refill silence, final padding, discarded queued frames and host-reported underflows. Once drained or aborted, `enqueued_frames = frames + discarded_frames` and `callback_frames = frames + starved_frames + padding_frames`. Reports concern callback delivery, not acoustic output. For buffered playback the runtime's sink write measures enqueue time. Live device counters include the first callback with content.
- This is a Python callback on PortAudio. It performs no model work or waiting. Scheduling, driver latency and real hardware underruns still require device tests.

Run `python -m examples.playback_bench` to simulate five 40 ms blocks arriving at 0, 40, 140, 160 and 180 ms at 24 kHz. All three settings preserved every one of the 4,800 source frames in order.

| Target | First callback | Inserted silence |
| ---: | ---: | ---: |
| 10 ms | 0 ms | 60 ms |
| 80 ms | 40 ms | 40 ms |
| 120 ms | 140 ms | 0 ms |

This deterministic schedule illustrates the latency tradeoff. It does not predict an optimal setting for a specific speaker.

## Russian counted nouns

```sh
python -m pip install '.[morphology]'
s2s -c examples/counts.toml normalize "До 23 ламп, к 2 столам, через 1 минуту."
```

The optional `profile.counted_ru` rule handles an unsigned integer followed immediately by a lowercase inanimate common noun. It inflects both the numeral and noun. Examples include `22 лампа → двадцать две лампы`, `до 23 лампа → до двадцати трёх ламп` and `к 2 стол → к двум столам`. Supported contexts include nominative counts and selected genitive, dative, instrumental, prepositional and accusative prepositions.

The rule skips ambiguous noun readings, animate nouns, uncertain prepositions, decimal components, marked words and pronunciation locks. Other enabled number or stress processors can still operate on skipped phrases. Keep them disabled when inspecting only the morphology rule. This limited grammar cannot infer case from arbitrary verbs or coordinate intervening adjectives. The [example](../examples/counts.toml) enables companion date, clock and unit processing.

The optional extra installs [pymorphy3](https://github.com/no-plagiarism/pymorphy3) 2.0.6 and [Russian dictionaries](https://pypi.org/project/pymorphy3-dicts-ru/) 2.4.417150.4580142 (packages declare MIT), with linguistic data from [OpenCorpora](https://opencorpora.org/) and [num2words](https://github.com/savoirfairelinux/num2words) (LGPL). Review the separate [OpenCorpora attribution and share-alike terms](https://creativecommons.org/licenses/by-sa/3.0/) before redistributing dictionary data or adaptations. No external dictionary or model is bundled.
