"""
event_bus.py — Thread-safe pub/sub Event Bus with Tkinter main-thread drain.

Design:
  - Workers publish events from any thread via publish() (queue.Queue is thread-safe).
  - Handlers are ALWAYS called on the Tkinter main thread via the root.after() drain loop.
  - _drain_once() is the testable core: no root.after() call, no Tkinter dependency.
  - _drain() wraps _drain_once() and reschedules itself via root.after().
"""
from __future__ import annotations

import logging
import queue
from typing import Callable

logger = logging.getLogger("QuantBot.EventBus")


class EventBus:
    """Minimal pub/sub bus bridging background threads to the Tkinter main thread."""

    def __init__(self, poll_interval_ms: int = 50) -> None:
        self._queue: queue.Queue = queue.Queue()
        self._handlers: dict[type, list[Callable]] = {}
        self._poll_interval_ms = poll_interval_ms
        self._root = None
        self._after_id = None

    # ── Subscription ─────────────────────────────────────────────────────────

    def subscribe(self, event_type: type, handler: Callable) -> None:
        """Register handler to be called when an event of event_type is drained."""
        self._handlers.setdefault(event_type, []).append(handler)

    def unsubscribe(self, event_type: type, handler: Callable) -> None:
        """Remove a previously registered handler. No-op if not subscribed."""
        lst = self._handlers.get(event_type)
        if lst and handler in lst:
            lst.remove(handler)

    # ── Publishing (thread-safe) ──────────────────────────────────────────────

    def publish(self, event: object) -> None:
        """Put event on the queue. Safe to call from any thread."""
        self._queue.put_nowait(event)

    # ── Drain ─────────────────────────────────────────────────────────────────

    def _drain_once(self) -> None:
        """Drain every event currently in the queue and dispatch to handlers.

        No Tkinter calls — fully testable without a CTk root.
        Handler exceptions are caught and logged; subsequent handlers still run.
        """
        try:
            while True:
                event = self._queue.get_nowait()
                for handler in list(self._handlers.get(type(event), [])):
                    try:
                        handler(event)
                    except Exception as exc:
                        logger.error(
                            "EventBus: handler %s raised for %s — %s",
                            getattr(handler, "__name__", repr(handler)),
                            type(event).__name__,
                            exc,
                        )
        except queue.Empty:
            pass

    def _drain(self) -> None:
        """Drain queue then reschedule via root.after(). Called only from Tkinter."""
        self._drain_once()
        if self._root is not None:
            self._after_id = self._root.after(self._poll_interval_ms, self._drain)

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self, root) -> None:
        """Begin the drain loop. Must be called from the main (Tkinter) thread."""
        self._root = root
        self._drain()

    def stop(self) -> None:
        """Cancel the drain loop. Call on app close before destroy()."""
        if self._root is not None and self._after_id is not None:
            try:
                self._root.after_cancel(self._after_id)
            except Exception:
                pass
        self._root = None
        self._after_id = None


__all__ = ["EventBus"]
