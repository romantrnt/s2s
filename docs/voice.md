# Voice processing

[Configure a pipeline](https://romantrnt.github.io/s2s/#configure) · [Schema](schema.json) · [Stress profile](../examples/stress.toml) · [PCM example](../examples/loopback.py)

## Choose a boundary

| Need | Entry point | What runs |
| --- | --- | --- |
| STT only | `s2s asr input.wav`, `s2s listen`, `await runtime.transcribe(pcm)` | One transcript |
| Incremental English STT | `sphinx_stream(frames)` | PocketSphinx decoder consumes successive frames of one utterance. EOF finalizes it |
| Local turn segmentation | `runtime.transcribe_stream(frames)` | Onset, pre-roll and endpointing with optional revisable prefix **redecoding**. Set `audio.transcript_windows = 8` for 256 ms steps |
| Chat or validated text | `s2s reply "Hello"`, `runtime.replies(text_or_pcm)` | Streams checked text blocks. Chat off passes through the input |
| Inspect pronunciation | `s2s -c local.toml --metrics normalize "Текст"` | No chat, validator or audio. Counters go to stderr |
| Synthesis only | `s2s say "Hello"`, `await runtime.render(text, direct=True)` | Bypasses chat, keeps validation and voice processing |
| Full turn | `s2s file input.wav`, `s2s mic`, `await runtime.run(source, sink)` | Source can also be an async iterator of text deltas |
| Application transport | `async with audio_stream(runtime, source) as blocks` | Bounded output with backpressure. Leaving early cancels the turn |

```mermaid
flowchart LR
  PCM --> ASR --> Text
  Text --> Chat[Optional chat]
  Chat --> Gate[Full validation or chunk checks]
  Gate --> Prep[Profile and pronunciation]
  Prep --> Voice --> Conversion[Optional RVC] --> Output
  Prep --> R[RUAccent]
  Prep --> A[Accentik]
  R --> Vote
  A --> Vote
  Vote --> Voice
```

From the checkout with eSpeak and `.[demo]` installed, run `python -m examples.loopback`. This passes synthetic audio through real incremental recognition, then streams synthesized audio to a counter without opening devices. For an application-owned WebSocket, adapt the receive iterator to `pcm_frames` and send each `block.raw()` as binary. The input contract is mono signed little-endian 16-bit PCM in packets of at most one second. The receiver preserves odd byte boundaries and flushes the soxr filter on EOF. Send the output rate separately. A socket server, authentication, WebRTC negotiation, packet loss concealment and network jitter buffering remain with the application.

```python
from s2s_core import Runtime, audio_stream, pcm_frames

async def handle(incoming, send):
    with Runtime() as runtime:
        async for event, text in runtime.transcribe_stream(pcm_frames(incoming, 48000)):
            if event == "partial" or not text.strip():
                continue
            async with audio_stream(runtime, text) as blocks:
                async for block in blocks:
                    await send(block.raw())  # default 24 kHz PCM16
```

This example is sequential. For continuous capture during playback use the live driver or a separate capture task with a bounded queue and explicit cancellation. One Runtime owns one output turn. Keep asynchronous generators scoped to their consumer. A replacement turn cancels the previous output. A running native function may finish later on its own worker.

## Russian stress

Russian word stress based on [Accentik by TeraSpace](https://huggingface.co/TeraSpace/accentik). The optional audio-v3 stress head uses an FP32 conversion. Read the [model license](https://huggingface.co/TeraSpace/accentik/blob/daad4bfd2bdc795fcf4d0dd5346c009036af56b9/LICENSE), including the incorporated BigScience Open RAIL-M usage restrictions and public attribution requirement. Retain license and notice files with any derivative, identify changes and respect the separate Apache 2.0 encoder and tokenizer terms. Review [RUAccent v2](https://huggingface.co/ruaccent/accentuator-v2) separately. No model or dictionary is distributed here. Identify generated speech as synthetic.

Use a dedicated Python 3.12 CPU environment for conversion. Install PyTorch for your platform. The following example targets Linux x86-64. Review the downloaded Python files **before** enabling execution. Normal inference imports no checkpoint code. Store weights outside version control and use absolute paths if running elsewhere.

```sh
python -m pip install '.[stress]' huggingface_hub
hf download ruaccent/accentuator-v2 --revision 570b67d7dd5f76feeccaee992aada4b3cd7aac3a \
  --include 'homograph_small/*' 'stress_small/*' stress_patch.json.gz README.md --local-dir models/ruaccent
hf download TeraSpace/accentik --revision daad4bfd2bdc795fcf4d0dd5346c009036af56b9 --local-dir models/accentik
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==5.15.1 onnx==1.20.1 safetensors
# Only after reviewing and trusting this specific local snapshot
python -m examples.export_accentik models/accentik models/accentik.onnx --trust-reviewed-code
s2s -c examples/stress.toml --metrics normalize "Новый дверной замок и каталог."
python -m examples.stress_bench examples/stress.toml --holdout
```

The exporter checks logits and selected vowels against the original model on three input shapes before writing. Omit the destination for a memory-only check. For deployments only install `.[stress]` and supply the graph, tokenizer and/or RUAccent directory. Choose `stress.mode` from `off` (default), `ruaccent`, `accentik`, `paired`. Single modes need only their own assets. To synthesize, merge the stress and profile sections into [Shtorm settings](../examples/shtorm.toml). The example profile alone is intended for text inspection. A voice must understand the selected mark, either `plus` before a vowel or `acute` after it. A generic voice may read the plus sign aloud.

| Decision | Gate |
| --- | --- |
| RUAccent alone | Selected reading probability ≥ .995, or .98 for a homograph. Check that alternatives support the winning score |
| Accentik alone | Softmax ≥ `accentik_floor` (.95 by default). This score is uncalibrated |
| Paired | Require identical original word span and vowel. RUAccent ≥ .985 or .92 for homographs. Require Accentik ≥ .80, relaxed to .50 when RUAccent passes its standalone gate |
| Weak, missing or conflicting votes | Leave the word alone. No comparison or averaging across score scales |
| Worker error or deadline | `fallback = "abstain"` by default. Choose `"error"` to fail the turn or `"ruaccent"` for strict primary-only recovery in paired mode. Disagreement never activates fallback |

One job per model, CPU in parallel. `worker = "thread"` shares the process. `"process"` spawns one interpreter per model, so guard startup with `if __name__ == "__main__"`. Warmup exercises a homograph and allows 15 seconds. The first segment budget defaults to 50 ms, subsequent segments to 80 ms. Late results are discarded and a busy lane rejects additional work. These are wait limits, not hard termination of native inference. Cold startup is separate. Preparation can overlap synthesis of a preceding phrase. Segments above 220 characters and Accentik inputs above 128 tokenizer pieces are skipped. Scores never rewrite explicit marks, locked dictionary readings, single-vowel words or ё. The model sees unmarked text and the normalizer maps offsets back to original spans.

For a standalone async call use `await engine.annotate(text)` inside `with StressEngine(config.stress) as engine:`. For mixed markup and existing marks use `Normalizer(config.speech, config.profile, config.stress)` and close it after use. Inspect `engine.stats` to distinguish abstention, contention, timeout, fallback and cache hits. The legacy `speech.accent_dir` route is mutually exclusive with the scored engine.

## Measurements

Intel Core i5-10300H, Linux, Python 3.13, CPU, RUAccent 2.0.0 small and Accentik audio-v3 FP32, warmed models, cache disabled. [24 independently authored target words](../examples/stress_bench.py) scored once per mode, ten repetitions for timing only. No training-set labels or external model judgments were used. The model card describes RUAccent-derived labels, so the two votes can be correlated. This tiny diagnostic cannot establish general accuracy.

| Mode | Correct | Wrong | Abstained | Thread p50 / p95 ms | Process p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| RUAccent | 8 | 0 | 16 | 3.91 / 4.91 | 4.57 / 5.48 |
| Accentik | 17 | 1 | 6 | 8.07 / 12.25 | 6.53 / 9.06 |
| Paired | 13 | 0 | 11 | 9.45 / 13.21 | 8.91 / 12.34 |

Use `--worker process` for the second timing column. A separate five-pass run through Normalizer measured paired p50/p95 of 7.07/9.35 ms. With an injected missing Accentik provider and real RUAccent, 120/120 calls fell back at 3.99/4.75 ms. These are CPU text timings. A clean synthetic WAV → PocketSphinx → eSpeak turn produced its first memory PCM at 342 ms on this machine. No physical microphone, speaker, acoustic cancellation or barge-in latency was measured.

## Profiles and extensions

Use the TOML [profile](../examples/stress.toml) for literal, case-sensitive expansions and adjacent-word homographs. Longest matches win. Abbreviations expand before optional Russian number and date rendering. Pronunciation exceptions and `speech.lexicon` lock readings before model votes, with the latter winning duplicate keys. Dates accept ISO and DD.MM.YYYY. Check grammatical inflection and identifiers for your language. Tags, entities, URLs, emails, inline code and double-brace fields are protected during normalization. Marked XML-like text is held to EOF within the chunk maximum. This is not a validating SSML parser or an escaping layer.

Pass `before=` and `after=` callables to Normalizer, or supply your own `Runtime(normalize=...)` for another language. `Runtime(postprocess=...)` takes one PCM and must return PCM at the same output rate. The public `Transcriber`, `Chat`, `Voice`, and `Sink` protocols allow application plugins without modifying a registry. Use `fallback_voice(primary, backup, notify=callback)` only when both providers may receive the text. Failover stops once a PCM block has been delivered to avoid repeating speech. A backup is chosen per phrase. Use a trusted local backup.

## Capability inventory

| Area | Implemented and configurable | Remaining boundary |
| --- | --- | --- |
| Input | Device name/index, channel, bounded capture backlog, gap reset, streaming resampling, pre-roll, onset/hold, silence and duration limit, optional Silero, RMS floor and adaptive `noise_ratio` | No neural denoiser, wake word or semantic endpoint predictor |
| ASR | PocketSphinx, Faster Whisper, compatible API. Whisper exposes language, beam, `compute`, `cpu_threads` (0 lets backend choose), `device_index`, `previous_text`, `vad_filter` | GPU scheduling is explicit. Whisper prefix mode repeats decoding. API prefixes disabled |
| Coordination | ASR, normalization and synthesis lanes, queue limits, deadlines, async cancellation, warmup, event timing and validator hooks | No cross-session scheduler, speculative speech or automatic GPU migration |
| Speech | eSpeak, Piper length scale and speaker ID, VoxCPM2/Shtorm steps, guidance and initial/subsequent buffering. RVC on complete phrases in a separate interpreter | New controls tested structurally. See [existing neural evidence](../README.md). No new GPU, Vox, Shtorm or RVC weight test. No resident conversion daemon |
| Playback | `gain`, `attack_ms`, `release_ms`, `silence_ms`, optional `target_rms_db` with peak guard. Output underruns invalidate the echo reference. `restart_limit` bounds stream reopen attempts | RMS leveling is block based. No LUFS metering, overlap-add, host watchdog, or replay of interrupted audio |
| Echo | Experimental `audio.echo = "speex"` uses system libspeexdsp, 16 kHz input and output, 20 ms frames, 100 ms tail, `echo_delay_ms`, ADC timestamps and estimated DAC time. Invalid playback alignment drops capture | Shared device clock required. Synthetic DSP test only. Use headphones and verify locally |
| Reuse | `stress.cache` bounds phrase entries. `tts_cache_seconds` and `tts_cache_items` bound complete generated phrases before conversion. Both off by default | Enabling retains text or generated audio in memory. Scope a runtime to one user and fixed settings |
| Policy | Full or per-chunk approval, custom callables, optional remote judge | No built-in domain content, prompts, speaker identity, deployment supervision or redistribution of models |

Design references include [Pipecat](https://github.com/pipecat-ai/pipecat) for composable transports, [LiveKit Agents](https://github.com/livekit/agents) for provider and turn boundaries, [Faster Whisper](https://github.com/SYSTRAN/faster-whisper) for CPU and VAD controls, [Sherpa-ONNX](https://github.com/k2-fsa/sherpa-onnx) for the distinction between online and batch recognition, and [python-soxr](https://python-soxr.readthedocs.io/en/latest/soxr.html) for streaming resampling. These references do not imply an adapter for each framework.
