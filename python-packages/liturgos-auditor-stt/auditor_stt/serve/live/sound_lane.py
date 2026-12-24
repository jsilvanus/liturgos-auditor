"""Sound lane of a live session: classify all incoming audio, not only the speech.

The speech path hands over only segments that Silero VAD marked as speech, so organ music,
bells and applause without voice never reached the classifier. This lane runs on the raw PCM
of the stream, beside the speech segmenter, and it never waits for or changes the speech path.

The reader thread cuts the PCM into classifier windows and queues them. A worker thread runs
the classifier and the debouncer. When the worker falls behind, the oldest waiting window is
dropped and counted (the newest one is kept), so a label waits for at most about two classifier
runs. A slow model cannot stall the reader or delay a speech caption.
"""

import logging
import queue as thread_queue
import threading

import numpy as np

from ...sound import SoundDebouncer, tags_from_scores

logger = logging.getLogger(__name__)

# Two windows waiting at most: a label waits for at most about two classifier runs, not eight.
# The queue does not explain a minute-long delay on its own: that needs a classifier of ~8 s per
# window. The stamp error seen on 2026-12-24 came from the lane's clock (see RESYNC below).
# A chunk whose clock differs from the lane's expected time by more than this re-anchors the lane.
# Without it, a gap in the audio left every later sound stamped too early by the size of the gap.
RESYNC_TOLERANCE_SECONDS = 0.05
QUEUE_WINDOWS = 2
CLOSE_TIMEOUT_SECONDS = 5.0
LOG_EVERY_WINDOWS = 100


class SoundLane:
    def __init__(self, classifier, *, window_samples, sample_rate, now, post, debouncer=None, name="auditor-sound"):
        if window_samples <= 0:
            raise ValueError("window_samples must be positive")
        self._classifier = classifier
        self._window = int(window_samples)
        self._rate = sample_rate
        self._now = now
        self._post = post  # called on the reader/worker thread with each sound event; must be thread-safe
        self._debouncer = debouncer if debouncer is not None else SoundDebouncer()
        self._queue = thread_queue.Queue(maxsize=QUEUE_WINDOWS)
        self._pending = np.zeros(0, dtype=np.float32)
        self._pending_wall = None
        self._closed = False
        self.classified = 0
        self.dropped = 0
        self.resyncs = 0
        # Diagnostics: seconds from the end of the window to the end of its classification (last and worst).
        self.last_lag_seconds = None  # seconds from the window's end to its classification, on the session clock
        self.worst_lag_seconds = 0.0
        self._thread = threading.Thread(target=self._work, name=name, daemon=True)
        self._thread.start()

    # --- reader side (never blocks) ----------------------------------------

    def discard_pending(self):
        """Forget the partial window, e.g. when a new connection restarts the clock."""
        self._pending = np.zeros(0, dtype=np.float32)
        self._pending_wall = None

    def feed(self, samples, wall_start):
        """Add float32 mono samples whose first sample is at `wall_start` (seconds, the session's clock).

        The lane follows that clock. When the chunk's time differs from where the lane expects it
        (audio missing from the stream, or the clock was pinned to the sender's capture stamps),
        the lane re-anchors and drops its partial window. Otherwise the chunk continues the timeline.
        """
        if self._closed or len(samples) == 0:
            return
        if self._pending.size == 0:
            self._pending_wall = wall_start
        elif abs(wall_start - (self._pending_wall + self._pending.size / self._rate)) > RESYNC_TOLERANCE_SECONDS:
            self.resyncs += 1
            self._pending = np.zeros(0, dtype=np.float32)
            self._pending_wall = wall_start
        self._pending = np.concatenate([self._pending, np.asarray(samples, dtype=np.float32)])
        while self._pending.size >= self._window:
            window = self._pending[: self._window].copy()
            self._submit(window, self._pending_wall)
            self._pending = self._pending[self._window :]
            self._pending_wall += self._window / self._rate

    def _submit(self, window, wall):
        self._put((window, wall))

    def _put(self, item):
        """Queue an item; when full, drop the oldest waiting window so the newest one is kept."""
        while True:
            try:
                self._queue.put_nowait(item)
                return
            except thread_queue.Full:
                try:
                    old = self._queue.get_nowait()
                except thread_queue.Empty:
                    continue
                if old is not None:
                    self.dropped += 1

    # --- worker side ---------------------------------------------------------

    def _work(self):
        while True:
            item = self._queue.get()
            if item is None:
                break
            window, wall = item
            try:
                scores = self._classifier.scores(window)
                tags = tags_from_scores(scores, self._classifier.labels)
                events = self._debouncer.update(wall, tags)
            except Exception:  # noqa: BLE001 - one bad window must not stop the lane
                logger.warning("Sound window failed; skipped")
                continue
            self.classified += 1
            lag = self._now() - (wall + len(window) / self._rate)
            self.last_lag_seconds = lag
            self.worst_lag_seconds = max(self.worst_lag_seconds, lag)
            if self.classified % LOG_EVERY_WINDOWS == 0:
                logger.info(
                    "sound lane: classified=%d dropped=%d last_lag=%.1fs worst_lag=%.1fs",
                    self.classified, self.dropped, lag, self.worst_lag_seconds,
                )
            for event in events:
                self._post(event)
        for event in self._debouncer.flush(self._now()):
            self._post(event)

    def close(self):
        """Blocking: stop the worker after the queued windows and post the closing events. Idempotent."""
        if self._closed:
            return
        self._closed = True
        self._put(None)
        self._thread.join(CLOSE_TIMEOUT_SECONDS)
