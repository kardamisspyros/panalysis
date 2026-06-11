"""
async_loop.py
=============
Single persistent asyncio event loop for bridging the synchronous world
(Tkinter callbacks, daemon threads) to the async ExecutionEngine.

Why a shared loop?
------------------
ExecutionEngine.on_signal() is a coroutine that serialises concurrent calls
per symbol via a cached asyncio.Lock (execution_engine.ExecutionEngine
._symbol_locks). An asyncio.Lock is bound to the event loop that created it,
so dispatching each signal through a throw-away ``asyncio.run()`` would bind
the lock to a loop that is then closed — the next signal for the same symbol
would raise "bound to a different event loop". Keeping ONE loop alive for the
whole application lifetime avoids that and matches the CTk/asyncio bridge
pattern mandated by the project architecture.

This module never calls ``asyncio.run()`` and never blocks the loop thread,
so it cannot violate the "no asyncio.run() inside a running loop" rule.
"""
from __future__ import annotations

import asyncio
import threading
from typing import Any, Coroutine

_loop: asyncio.AbstractEventLoop | None = None
_start_lock = threading.Lock()


def get_loop() -> asyncio.AbstractEventLoop:
    """Return the shared background event loop, starting it on first use.

    The loop runs forever on a dedicated daemon thread, so it shuts down
    automatically when the process exits.
    """
    global _loop
    with _start_lock:
        if _loop is None or _loop.is_closed():
            _loop = asyncio.new_event_loop()
            threading.Thread(
                target=_loop.run_forever,
                name="async-exec-loop",
                daemon=True,
            ).start()
        return _loop


def run_sync(coro: Coroutine, timeout: float | None = 30.0) -> Any:
    """Run *coro* on the shared loop from a synchronous context and block.

    Parameters
    ----------
    coro : Coroutine
        The coroutine to execute (e.g. ``engine.on_signal(...)``).
    timeout : float | None
        Seconds to wait for completion before raising
        ``concurrent.futures.TimeoutError``. ``None`` waits indefinitely.

    Returns
    -------
    Any
        Whatever *coro* returns. Exceptions raised inside *coro* propagate
        to the caller unchanged.
    """
    loop = get_loop()
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    return future.result(timeout=timeout)
