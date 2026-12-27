"""One monotonic time budget for a whole request, shared by all its attempts."""

import time
from contextlib import contextmanager


class DeadlineExceeded(Exception):
    """The request ran out of time before any attempt could start answering."""


class Deadline:
    """Counts from creation. ``seconds`` of 0 means no deadline."""

    def __init__(self, seconds=0.0):
        self.seconds = float(seconds or 0)
        self._ends = time.monotonic() + self.seconds if self.seconds else None

    def __bool__(self):
        return self._ends is not None

    def remaining(self):
        """Seconds left, never negative; None without a deadline."""
        return None if self._ends is None else max(0.0, self._ends - time.monotonic())

    @property
    def expired(self):
        return self.remaining() == 0.0

    @contextmanager
    def holding(self, lock):
        """Hold ``lock``, giving up when the time is spent waiting for it."""
        left = self.remaining()
        if not lock.acquire(timeout=-1 if left is None else left):
            raise DeadlineExceeded
        try:
            yield
        finally:
            lock.release()
