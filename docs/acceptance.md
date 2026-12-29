# Voice runtime checks

[Configuration guide](voice.md) · [Responsive preset](../examples/responsive.toml) · [Signal checks](../tests/test_processing.py) · [CPU benchmark](../examples/processing_bench.py)

Run these commands from the checkout with Python 3.11+ and eSpeak installed. They use synthetic input and in-memory signals. WAV destinations must be new.

```sh
python -m pip install '.[demo]' num2words
python -m unittest discover -s tests
python -m examples.loopback
python -m examples.processing_bench
s2s demo -o source.wav
s2s -c examples/responsive.toml --metrics file source.wav -o output.wav
s2s inspect output.wav
```

## What changes a turn

See [process and playback measurements](workers.md) for worker reuse, failure recovery, callback prefill and Russian counts. The callback tests use simulated arrivals and a fake host stream.

| Stage | Behavior and evidence | Boundaries |
| --- | --- | --- |
| Recognition | Local PocketSphinx incremental decoder and WAV round trip run in CI. [Neural example](../examples/neural.py) exercises Faster Whisper and Piper with supplied models | The additional Whisper score calculation has synthetic metadata tests. No new GPU or remote service measurement |
| Endpoint | 16 kHz windows of 512 samples, bounded pre-roll, noise floor, separate onset and hold, confirmation and forced end. Synthetic tests span quiet gaps and playback | No semantic turn detector. Device selection, echo and interruption need local hardware validation |
| Text | Decimal and abbreviation lookahead, natural stops, opener grouping, word caps, pause handling, validated output | A long token can fail the character bound. Markup is buffered within the limit. Word caps count whitespace-delimited tokens |
| Preparation | Independent text lane, dictionaries, [paired stress with actual CPU models](voice.md#measurements), explicit Russian number, date, time and unit rules | No universal morphology, arbitrary equations, voice-specific vocabulary or automatic language detection |
| Synthesis | Local model reuse, streaming adapters, opt-in complete phrase cache, optional RVC and fallback before delivery | VoxCPM2 and Shtorm use adapter tests. RVC has process and routing checks. Resident Piper CPU tested, RVC protocol tested with a synthetic converter. No real RVC listening test or bound on native allocations |
| Concurrency | Serialized recognition and synthesis, parallel preparation, bounded text and PCM queues, output cancellation, warmup | Running native calls can finish after cancellation. No distributed scheduler, resource reservation or transparent GPU recovery |
| Audio | Sample rate conversion with phrase-local filter state, level control, crossfade and release tests | Optional shared-clock SpeexDSP has synthetic coverage. No reference-device calibration, acoustic quality or loudness certification |
| Recovery | Gap invalidation, stream reopen budget, queue backpressure, late-result suppression, timeout and cancellation tests | No host supervisor, cross-process restart journal or automatic replay |
| Validation | Full reply or per chunk, replaceable judge and compatible API contract tests | Application owns policy. Earlier accepted chunks can already have played |
| Timing | First PCM, sink writes, queue depth and wait, first successful device write, gap and underflow counters | A successful write does not measure sound at the listener. No default persistent recording or trace storage |

## Tuning the next phrase

Set `chunks.first_words` and `chunks.later_words` separately. Zero disables each cap. Once another word has begun, the splitter prefers a completed sentence, then a comma, colon, semicolon or em dash in the latter half of the word budget, then a space. The character maximum still applies. Use the separate targets for scripts without spaces.

When `chunks.pause_ms` is positive, an idle text provider can release a complete sentence with confirmed lookahead. The outstanding read stays alive. A partial word or a terminal dot without lookahead waits for more input or EOF. Full validation always waits for the complete reply. The idle clock applies while waiting for the next delta and does not bound a model call.

`audio.pcm_block_ms` splits large synthesis results before queueing. At 24 kHz, a 40 ms cap and queue size two allow at most 1,920 mono float32 samples of queued audio, 7,680 bytes. This excludes model output, in-flight blocks, filter state, the sink and complete phrases buffered by RVC. The cap enables streaming resampling automatically. You can also set `audio.streaming_resample = true` independently. Filter state carries across adjacent blocks of one sample rate and drains at a rate change or phrase boundary. A filter may delay the first output on very short blocks.

## Reproducible synthetic results

One Linux CPU run on an i5-10300H with Python 3.13 used five turns per pause setting. A provider sent a complete sentence and the start of another, then stalled for 200 ms. Median time to the first **text** block went from 200.88 ms to 50.76 ms with a 50 ms idle setting. No synthesis or network was involved.

A one-second sinusoid split into 793-sample blocks at 22,050 Hz was resampled to 24,000 Hz. Independent conversions yielded 23,997 frames with common-prefix RMS error 0.05246 against a single full conversion. Stateful conversion yielded 24,000 frames with zero measured error on this build. The example checks agreement within numerical tolerance. Synthetic tests establish sample continuity for this case only.

## Capture, language and diagnostics

- For interruptions, `capture.barge_onset` and `barge_sustain` default to 0.55 and 0.32 and never lower normal thresholds. Set `barge_confirm_ms` or `barge_min_rms` to require consecutive strong evidence while a reply is active. Confirmation uses at least the normal duration, rounded up to a 32 ms window. A 320 ms setting needs ten consecutive qualifying windows. A turn may still be generating its first sound. Tune on the actual device before enabling loudspeaker use.
- `profile.units_ru` covers whole quantities with ч, мин, м, км, кг and л. It handles common number agreement and selected prepositions such as от, до and к. `profile.clock_ru` expands valid 24-hour HH:MM. Install num2words. Abbreviations run first, so remove conflicting expansions from your profile. Use a custom normalizer for inflected prose, currency, fractions or domain conventions.
- `await runtime.transcribe_detailed(pcm)` returns text and optional segment statistics. For Faster Whisper, speech score is the mean of one minus no-speech probability. Token score is the exponential of mean segment log probability. Quality is the lower score. Missing or invalid fields yield no score. Values below 0.45 emit `weak_recognition` on a full audio turn and do not silently drop words. These proxies are uncalibrated. `s2s --metrics asr input.wav` writes the scores to stderr and the transcript to stdout.
- `s2s inspect input.wav` reports sample count, level, near-clipping samples and optional pitch statistics without ASR. The final pitch change compares four recent voiced windows against up to sixteen preceding windows in semitones. Noise, music, octave errors and long pauses can make the estimate misleading. No semantic intent is inferred.
- `Event.depth` and `text_depth` report queued items. `wait_ms` on queued events measures enqueue duration, including any backpressure. On `written` it measures the sink call. In live mode `--metrics` also reports device counters at exit. The first write time resets per turn, other totals and maxima cover the session. An over-budget call took longer than its audio duration, which alone does not prove an underrun.
