"""Sound lane of a live session: classify all incoming audio, not only the speech.

The speech path hands over only segments that Silero VAD marked as speech, so organ music,
bells and applause without voice never reached the classifier. This lane runs on the raw PCM
of the stream, beside the speech segmenter, and it never waits for or changes the speech path.

The reader thread cuts the PCM into classifier windows and queues them. A worker thread runs
the classifier and the debouncer. When the worker falls behind, the newest window is dropped
and counted, so a slow model cannot stall the reader or delay a speech caption.
"""

import logging
import queue as thread_queue
import threading

import numpy as np

from ...sound import SoundDebouncer, tags_from_scores

logger = logging.getLogger(__name__)

QUEUE_WINDOWS = 8  # about 8 s of audio waiting for the classifier at 0.96 s windows
CLOSE_TIMEOUT_SECONDS = 5.0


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
        self._thread = threading.Thread(target=self._work, name=name, daemon=True)
        self._thread.start()

    # --- reader side (never blocks) ----------------------------------------

    def discard_pending(self):
        """Forget the partial window, e.g. when a new connection restarts the clock."""
        self._pending = np.zeros(0, dtype=np.float32)
        self._pending_wall = None

    def feed(self, samples, wall_start):
        """Add contiguous float32 mono samples whose first sample is at `wall_start` (seconds).

        `wall_start` is only used when no partial window is waiting; later chunks continue
        the same timeline.
        """
        if self._closed or len(samples) == 0:
            return
        if self._pending.size == 0:
            self._pending_wall = wall_start
        self._pending = np.concatenate([self._pending, np.asarray(samples, dtype=np.float32)])
        while self._pending.size >= self._window:
            window = self._pending[: self._window].copy()
            self._submit(window, self._pending_wall)
            self._pending = self._pending[self._window :]
            self._pending_wall += self._window / self._rate

    def _submit(self, window, wall):
        try:
            self._queue.put_nowait((window, wall))
        except thread_queue.Full:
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
            for event in events:
                self._post(event)
        for event in self._debouncer.flush(self._now()):
            self._post(event)

    def close(self):
        """Blocking: stop the worker after the queued windows and post the closing events. Idempotent."""
        if self._closed:
            return
        self._closed = True
        try:
            self._queue.put(None, timeout=CLOSE_TIMEOUT_SECONDS)
        except thread_queue.Full:
            logger.warning("Sound lane did not drain in time; closing without its last events")
            return
        self._thread.join(CLOSE_TIMEOUT_SECONDS)
