"""Private, length-bounded local pipe protocol. RVC needs only the standard library here."""

import json
import os
import struct
import sys
from pathlib import Path

HEADER = struct.Struct("!cIII")
LIMIT = 36_000_000


def send(stream, kind, seq, payload=b"", rate=0):
    if len(payload) > LIMIT:
        raise ValueError("oversized message")
    stream.write(HEADER.pack(kind, seq, len(payload), rate))
    stream.write(payload)
    stream.flush()


def receive(stream):
    data = stream.read(HEADER.size)
    if not data:
        raise EOFError
    kind, seq, size, rate = HEADER.unpack(data)
    if size > LIMIT:
        raise ValueError("oversized message")
    payload = stream.read(size)
    if len(payload) != size:
        raise EOFError
    return kind, seq, payload, rate


def prepare(settings):
    if settings["kind"] == "speech":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from s2s_core.backends import Synthesizer
        from s2s_core.config import Speech

        synth = Synthesizer(Speech(**settings["speech"]))

        def infer(data):
            text = data.decode("utf-8")
            if not 0 < len(text) <= 4096:
                raise ValueError("invalid phrase")
            for block in synth(text):
                # Keep each frame small without changing precision or sample rate.
                for i in range(0, len(block.samples), 65536):
                    yield (
                        block.samples[i : i + 65536].astype("<f4", copy=False).tobytes(),
                        block.rate,
                    )

        return infer
    if settings["kind"] != "rvc":
        raise ValueError("unknown worker")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rvc_worker import load

    converter = load(*settings["args"])

    def convert(data):
        import tempfile

        with tempfile.TemporaryDirectory(dir=".") as tmp:
            src = Path(tmp) / "in.wav"
            out = Path(tmp) / "out.wav"
            src.write_bytes(data)
            converter.infer_file(str(src), str(out))
            if out.stat().st_size > LIMIT:
                raise ValueError("oversized WAV")
            yield out.read_bytes(), 0

    return convert


def serve(factory=prepare):
    # Keep native library messages off the binary channel.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as out:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        seq = 0
        try:
            kind, seq, data, _ = receive(sys.stdin.buffer)
            if kind != b"I" or seq or len(data) > 65536:
                raise ValueError
            infer = factory(json.loads(data))
            send(out, b"R", 0)
            while True:
                kind, seq, data, _ = receive(sys.stdin.buffer)
                if kind != b"Q" or not seq:
                    raise ValueError
                for payload, rate in infer(data):
                    send(out, b"P", seq, payload, rate)
                send(out, b"D", seq)
        except EOFError:
            return
        except Exception as exc:
            send(out, b"E", seq, type(exc).__name__.encode("ascii", "replace")[:80])


if __name__ == "__main__":
    serve()
