"""Experimental shared-clock 16 kHz acoustic echo cancellation."""

import ctypes as c
import math
from collections import deque
from ctypes.util import find_library

import numpy as np


class Echo:
    def __init__(self, delay_ms):
        name = find_library("speexdsp")
        if not name:
            raise OSError("install libspeexdsp")
        api = self.api = c.CDLL(name)
        handle = c.c_void_p
        array = np.ctypeslib.ndpointer(np.int16, ndim=1, shape=(320,), flags="C_CONTIGUOUS")
        api.speex_echo_state_init.argtypes = [c.c_int, c.c_int]
        api.speex_echo_state_init.restype = handle
        api.speex_echo_ctl.argtypes = [handle, c.c_int, handle]
        for func, types in [
            (api.speex_echo_cancellation, [handle, array, array, array]),
            (api.speex_echo_state_reset, [handle]),
            (api.speex_echo_state_destroy, [handle]),
        ]:
            func.argtypes = types
            func.restype = None
        self.delay = delay_ms / 1000
        self.history = deque(maxlen=100)
        self.state = api.speex_echo_state_init(320, 3200)
        if not self.state:
            raise MemoryError
        if api.speex_echo_ctl(self.state, 24, c.byref(c.c_int(16000))):
            self.close()
            raise RuntimeError("cannot initialize SpeexDSP")
        self.reset()

    def close(self):
        if self.state:
            self.api.speex_echo_state_destroy(self.state)
            self.state = None

    def reset(self):
        self.api.speex_echo_state_reset(self.state)
        self.history.clear()
        self.end = None
        self.last = None

    def render(self, block, dac):
        if not math.isfinite(dac) or not 0 < len(block) <= 320:
            raise ValueError("invalid reference")
        if self.end is None or abs(dac - self.end) > 0.06:
            self.reset()
            self.end = dac
        self.history.append((self.end, block.copy()))
        self.end += len(block) / 16000

    def capture(self, block, adc, active):
        if not self.history:
            return None if active else block
        if (
            len(block) != 320
            or not math.isfinite(adc)
            or adc <= 0
            or (self.last is not None and abs(adc - self.last - 0.02) > 0.005)
        ):
            self.reset()
            return None
        self.last = adc
        t = adc - self.delay
        if t < self.history[0][0] - 0.02 or t > self.end + 0.2:
            return None if active else block
        ref = np.zeros(320, np.float32)
        for start, data in reversed(self.history):
            i = round((start - t) * 16000)
            if i + len(data) <= 0:
                break
            if i < 320:
                ref[max(0, i) : min(320, i + len(data))] = data[max(0, -i) : 320 - i]

        def pcm(x):
            return (np.clip(x, -1, 1) * 32767).astype(np.int16)

        out = np.empty(320, np.int16)
        self.api.speex_echo_cancellation(self.state, pcm(block), pcm(ref), out)
        return out.astype(np.float32) / 32768
