import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path

from . import PCM, Config, Runtime, SentenceChunker
from .backends import espeak


def save(path, audio):
    with open(path, "xb") as target:
        target.write(audio.wav())


async def execute(args):
    cmd = args.command
    if cmd == "schema":
        print(json.dumps(Config.model_json_schema(), indent=2))
        return
    cfg = Config.load(args.config)
    if args.stress_strategy:
        if cfg.stress.mode != "paired":
            raise ValueError("--stress-strategy requires paired mode")
        cfg = cfg.model_copy(
            update={"stress": cfg.stress.model_copy(update={"strategy": args.stress_strategy})}
        )
    if cmd == "inspect":
        from .diagnostics import inspect_audio

        print(json.dumps(asdict(inspect_audio(PCM.read(args.wav, cfg.capture.channel)))))
        return
    if cmd == "check":
        print("configuration valid")
        return
    if cmd == "devices":
        import sounddevice as sd

        print(sd.query_devices())
        return
    if cmd == "normalize":
        from .text import Normalizer

        n = Normalizer(cfg.speech, cfg.profile, cfg.stress)
        try:
            print(n(args.text, first=True))
            if args.metrics:
                print(json.dumps(n.engine.stats), file=sys.stderr)
        finally:
            n.close()
        return
    if cmd == "chunks":
        splitter = SentenceChunker(cfg.chunks)
        for word in args.text.split():
            for block in splitter.feed(word + " "):
                print(block)
        for block in splitter.flush():
            print(block)
        return

    def report(event):
        if args.metrics:
            print(json.dumps(asdict(event)), file=sys.stderr)

    with Runtime(cfg, observe=report) as runtime:
        if args.warmup:
            await runtime.warmup()
        if cmd in ("listen", "mic"):
            from .live import DeviceStats, live

            device_stats = DeviceStats()
            try:
                result = await live(runtime, cmd == "listen", stats=device_stats)
            finally:
                if args.metrics:
                    print(json.dumps(asdict(device_stats)), file=sys.stderr)
            if result is not None:
                print(result)
            return
        if cmd == "reply":
            async for block in runtime.replies(args.text):
                print(block, flush=True)
            return
        if cmd == "demo":
            if cfg.service.chat or cfg.service.validator != "off" or cfg.asr.engine != "sphinx":
                raise ValueError("demo requires offline recognition and no remote service")
            source = espeak("two three", speed=150)
            text = await runtime.transcribe(source)
            print("recognized", repr(text))
            if not text.strip():
                raise ValueError("empty recognition")
            result = await runtime.render(text, direct=True)
        elif cmd in ("asr", "file"):
            audio = PCM.read(args.wav, cfg.capture.channel)
            if cmd == "asr":
                transcript = await runtime.transcribe_detailed(audio)
                if args.metrics:
                    print(
                        json.dumps(
                            {k: v for k, v in asdict(transcript).items() if k != "text"}
                        ),
                        file=sys.stderr,
                    )
                print(transcript.text)
                return
            result = await runtime.render(audio)
        elif cmd == "interactive":
            import sounddevice as sd

            from .live import speaker_for

            speaker = speaker_for(sd, cfg.capture, cfg.audio)
            try:
                while True:
                    try:
                        text = input("> ")
                    except EOFError:
                        break
                    if not text.strip():
                        break
                    speaker.begin_turn()
                    await runtime.run(text, speaker, direct=True)
                    await speaker.finish()
            finally:
                speaker.close()
            return
        else:
            result = await runtime.render(args.text, direct=cmd == "say")
        save(args.output, result)
        print(f"{args.output} · {result.rate} Hz · {len(result.samples) / result.rate:.2f} s")


def main():
    parser = argparse.ArgumentParser(prog="s2s", description="Compose and inspect speech turns")
    parser.add_argument("-c", "--config", type=Path)
    parser.add_argument("--metrics", action="store_true", help="write timing events to stderr")
    parser.add_argument("--warmup", action="store_true", help="prime local TTS before a turn")
    parser.add_argument(
        "--stress-strategy",
        choices=["conservative", "balanced", "coverage"],
        help="override paired word stress for this invocation",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in {
        "demo": "synthetic speech round trip",
        "inspect": "measure a WAV without recognition",
        "asr": "transcribe a WAV",
        "file": "speech to speech from WAV",
        "listen": "transcribe one microphone turn",
        "mic": "live conversation, Ctrl-C to stop",
        "say": "text to WAV, bypass chat",
        "reply": "print validated text without synthesis",
        "ask": "text via configured chat to WAV",
        "interactive": "type lines to speak directly",
        "devices": "list PortAudio endpoints",
        "check": "validate configuration",
        "schema": "emit JSON Schema",
        "normalize": "preview text sent to synthesis",
        "chunks": "inspect segmentation",
    }.items():
        sub = commands.add_parser(name, help=help_text)
        if name in ("asr", "file", "inspect"):
            sub.add_argument("wav")
        if name in ("say", "ask", "chunks", "normalize", "reply"):
            sub.add_argument("text")
        if name in ("demo", "file", "say", "ask"):
            sub.add_argument("-o", "--output", default="reply.wav")
    try:
        asyncio.run(execute(parser.parse_args()))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception as exc:
        print(f"s2s failed ({type(exc).__name__})", file=sys.stderr)
        if isinstance(exc, (ValueError, OSError, ImportError)):
            print(str(exc).split(" [type=")[0][:300], file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
