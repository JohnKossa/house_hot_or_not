"""A clock for timing model calls that stops while the machine sleeps.

Model seconds feed the GPU-hours budget. time.perf_counter() keeps counting
through sleep/hibernate on Windows, so a call in flight when the PC sleeps would
be charged for the whole night (and trip max_gpu_hours on wake). On Windows this
uses QueryUnbiasedInterruptTime, which excludes time spent suspended; elsewhere
time.monotonic() (CLOCK_MONOTONIC on Linux, which already excludes suspend).
"""

from __future__ import annotations

import sys
import time

if sys.platform == "win32":
    import ctypes

    _kernel32 = ctypes.WinDLL("kernel32")
    _qui = _kernel32.QueryUnbiasedInterruptTime
    _qui.argtypes = [ctypes.POINTER(ctypes.c_ulonglong)]
    _qui.restype = ctypes.c_int

    def awake_seconds() -> float:
        """Seconds the machine has been awake, from an arbitrary origin."""
        t = ctypes.c_ulonglong()
        _qui(ctypes.byref(t))         # cannot fail on Windows 7+; ~15.6 ms resolution, fine for calls of seconds
        return t.value / 1e7          # 100 ns units
else:
    def awake_seconds() -> float:
        """Seconds the machine has been awake, from an arbitrary origin."""
        return time.monotonic()
