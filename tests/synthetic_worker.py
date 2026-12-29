"""Test-only stand-ins under the real framed worker. No checkpoints."""

import os
import shutil
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "s2s_core"))
from worker_protocol import prepare, serve


class Copy:
    def infer_file(self, source, target):
        if os.environ.get("S2S_API_KEY"):
            raise RuntimeError
        shutil.copyfile(source, target)


def factory(settings):
    if settings["kind"] == "rvc":
        sys.modules["rvc_worker"] = types.SimpleNamespace(load=lambda *args: Copy())
        return prepare(settings)

    def blocks(text):
        if text == b"hang":
            time.sleep(30)
        if text == b"exit":
            os._exit(4)
        if text == b"bad":
            raise ValueError
        yield bytes(640), 16000
        yield bytes(320), 16000

    return blocks


if __name__ == "__main__":
    serve(factory)
