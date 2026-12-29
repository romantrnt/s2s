"""A single owned child per local provider. No sockets or untrusted object deserialization."""

import io
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from time import monotonic

import numpy as np

from .audio import PCM
from .worker_protocol import receive, send


class WorkerError(RuntimeError):
    pass


class Resident:
    def __init__(self, cfg, kind, *, script=None):
        self.cfg = cfg
        self.kind = kind
        self.script = script or Path(__file__).with_name("worker_protocol.py")
        self.child = None
        self.root = None
        self.closed = False
        self.slot = threading.Lock()
        self.state = threading.Lock()
        self.starts = self.requests = 0
        self.busy = False
        self.cancelled = False

    def settings(self):
        c = self.cfg
        if self.kind == "rvc":
            return {
                "kind": "rvc",
                "args": [
                    str(Path(c.model).resolve(strict=True)),
                    str(Path(c.index).resolve(strict=True)) if c.index else "",
                    c.device,
                    c.pitch,
                    c.index_rate,
                ],
            }
        speech = c.model_dump(
            include={
                "engine",
                "device",
                "voice",
                "speed",
                "piper_speaker",
                "piper_length",
                "vox_steps",
                "vox_guidance",
                "vox_first_ms",
                "vox_next_ms",
            }
        )
        if c.model:
            speech["model"] = str(Path(c.model).resolve(strict=True))
        return {"kind": "speech", "speech": speech}

    def _ensure(self):
        if self.closed:
            raise WorkerError("worker closed")
        if self.child and self.child.poll() is None:
            return
        self._retire()
        settings = json.dumps(self.settings()).encode()
        exe = sys.executable if self.kind == "speech" else str(Path(self.cfg.python).absolute())
        self.root = tempfile.TemporaryDirectory()
        allowed = {
            "PATH",
            "HOME",
            "LANG",
            "SYSTEMROOT",
            "TEMP",
            "TMP",
            "TMPDIR",
            "LD_LIBRARY_PATH",
            "CUDA_VISIBLE_DEVICES",
            "CUDA_PATH",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "XDG_CACHE_HOME",
        }
        env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
        env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        with self.state:
            if self.closed or self.cancelled:
                raise WorkerError("worker closed or cancelled")
            self.child = subprocess.Popen(
                [exe, "-I", "-u", str(self.script)],
                cwd=self.root.name,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=env,
                start_new_session=(os.name == "posix"),
            )
            self.starts += 1
        self._exchange(settings, 0, self.cfg.startup_timeout)

    def _exchange(self, data, seq, timeout):
        child = self.child

        def transact():
            if data is not None:
                send(child.stdin, b"Q" if seq else b"I", seq, data)
            kind, index, body, rate = receive(child.stdout)
            if index != seq:
                raise WorkerError("stale worker response")
            if kind == b"E":
                error = body[:80].decode("ascii", "replace")
                raise WorkerError(
                    "provider failed: " + (error if error.isidentifier() else "unknown")
                )
            if not seq and kind != b"R":
                raise WorkerError("worker not ready")
            return kind, body, rate

        expired = threading.Event()

        def stop():
            expired.set()
            if child.poll() is None:
                child.kill()

        if timeout <= 0:
            raise TimeoutError("worker deadline")
        watchdog = threading.Timer(timeout, stop)
        watchdog.daemon = True
        watchdog.start()
        try:
            return transact()
        except (EOFError, OSError) as exc:
            raise WorkerError("worker disconnected") from exc
        finally:
            watchdog.cancel()
            watchdog.join()
            if expired.is_set():
                raise TimeoutError("worker deadline") from None

    def _retire(self):
        with self.state:
            child, self.child = self.child, None
        if child:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=3)
            child.stdin.close()
            child.stdout.close()
        if self.root:
            self.root.cleanup()
            self.root = None

    def cancel(self):
        with self.state:
            if self.busy:
                self.cancelled = True
            if self.busy and self.child and self.child.poll() is None:
                self.child.kill()

    def close(self):
        with self.state:
            self.closed = True
        self.cancel()
        if self.slot.acquire(False):
            try:
                self._retire()
            finally:
                self.slot.release()

    def _job(self, data):
        if not self.slot.acquire(False):
            raise WorkerError("worker busy")
        with self.state:
            self.busy = True
            self.cancelled = False
        success = False
        try:
            self._ensure()
            self.requests += 1
            ident = (self.requests - 1) % 4294967295 + 1
            deadline = monotonic() + self.cfg.worker_timeout
            duration = 0.0
            while True:
                kind, payload, rate = self._exchange(data, ident, deadline - monotonic())
                data = None
                if kind == b"D":
                    if not duration:
                        raise WorkerError("empty worker output")
                    success = True
                    return
                if kind != b"P":
                    raise WorkerError("invalid worker frame")
                if self.kind == "rvc":
                    if rate or duration:
                        raise WorkerError("invalid conversion response")
                    block = PCM.read(io.BytesIO(payload))
                else:
                    block = PCM(np.frombuffer(payload, dtype="<f4").copy(), rate)
                duration += len(block.samples) / block.rate
                if duration > 90:
                    raise WorkerError("speech limit")
                start = monotonic()
                yield block
                deadline += monotonic() - start
        finally:
            with self.state:
                self.busy = False
            try:
                if not success or self.closed:
                    self._retire()
            finally:
                self.slot.release()
            if self.closed:
                self.close()

    def __call__(self, text):
        return self._job(text.encode())

    def convert(self, audio, cfg):
        (result,) = self._job(audio.wav())
        return result
