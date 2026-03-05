"""
sensor_buffer.py — Thread-safe ring buffer for a single sensor stream.

Each sensor has its own SensorBuffer instance.  Subscriber callbacks call
push() on the ROS executor thread; the inference thread calls get_window()
concurrently.  A threading.Lock protects the internal deque.
"""

import threading
import time
from collections import deque

import pandas as pd


class SensorBuffer:
    """
    Thread-safe sliding window buffer for one sensor.

    Stores rows as (timestamp_sec, row_dict) pairs.  Old rows that fall
    outside the retention window are trimmed on every push() call.

    Parameters
    ----------
    max_seconds : float
        How many seconds of history to retain.  Should be at least
        2 × window_size_sec to give the inference thread some headroom.
    """

    def __init__(self, max_seconds: float = 10.0) -> None:
        self._max_seconds = max_seconds
        self._data: deque[tuple[float, dict]] = deque()
        self._lock = threading.Lock()

    # ── Write API ─────────────────────────────────────────────────────────────

    def push(self, row: dict, timestamp: float | None = None) -> None:
        """
        Append a new sensor row to the buffer.

        Parameters
        ----------
        row : dict
            Column-name → value mapping for one sensor sample.
        timestamp : float, optional
            UNIX timestamp in seconds.  Defaults to time.time() if not given.
            Pass the ROS message stamp converted to seconds for best accuracy.
        """
        t = timestamp if timestamp is not None else time.time()
        with self._lock:
            self._data.append((t, row))
            # Trim samples that have fallen outside the retention window
            cutoff = t - self._max_seconds
            while self._data and self._data[0][0] < cutoff:
                self._data.popleft()

    # ── Read API ──────────────────────────────────────────────────────────────

    def get_window(self, seconds: float) -> pd.DataFrame | None:
        """
        Return the last ``seconds`` of buffered data as a DataFrame.

        Returns ``None`` if the buffer does not yet hold enough data
        (i.e. the oldest sample is more recent than ``seconds`` ago).

        The returned DataFrame has one row per sensor sample and one
        column per key in the row dicts.
        """
        with self._lock:
            if len(self._data) < 2:
                return None
            newest = self._data[-1][0]
            cutoff = newest - seconds
            rows = [row for t, row in self._data if t >= cutoff]

        if len(rows) < 2:
            return None
        return pd.DataFrame(rows)

    def has_data_for(self, seconds: float) -> bool:
        """
        Fast check — returns True if the buffer spans at least ``seconds``.

        Used by the inference trigger to avoid launching an expensive
        tsfresh extraction when sensors have not warmed up yet.
        """
        with self._lock:
            if len(self._data) < 2:
                return False
            span = self._data[-1][0] - self._data[0][0]
        return span >= seconds

    def clear(self) -> None:
        """Flush all buffered data (useful for testing or re-initialisation)."""
        with self._lock:
            self._data.clear()
