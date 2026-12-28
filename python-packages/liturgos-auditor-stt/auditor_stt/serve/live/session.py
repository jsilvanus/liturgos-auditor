"""Live sessions: pull, segment, transcribe, publish.

One session owns a reader thread (blocking reads of the PCM stream, clock check,
segmenter) and an asyncio task that sends each segment through the inference
queue at LIVE priority and publishes the text. Segments are handed over without
blocking the reader, so a slow model never stalls the stream; a segment that has
waited longer than `max_lag_seconds` is dropped with a status event instead.

Events (all JSON, `id` = the session's event counter):
  transcript  {sequence, text, language, start, end, wall_start, wall_end, delay_seconds}
  status      {state, ...}   starting, running, reconnecting, clock_reset, dropped, ended
  error       {message}

`start`/`end` are seconds since the session began; `wall_start`/`wall_end` are
absolute UTC (ISO 8601) taken from the clock anchor, so a consumer never needs to
know when the session started. Sessions are not durable.

`delay_seconds` holds each transcript back until `wall_end + delay_seconds`, so
text can line up with a stream that is itself delayed (a broadcast delay). The
times in the event stay those of the source; only the moment of publishing moves.

Per session, `delivery` may also push each transcript (after that hold) to a receiver
URL, see push.py; SSE events are emitted regardless.
"""

import asyncio
import fnmatch
import logging
import os
import queue as thread_queue
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import numpy as np

from ..jobs.fleet import FleetConfig, FleetStripper, FleetUnavailableError, _scrubber
from ..jobs.pipeline import carry_prompt
from ..queue import QueueFullError
from .clock import WallClock, iso
from ...sound import bracket
from .filters import DEFAULT_DROP_PHRASES, blocklisted, no_speech, too_short
from .push import PushDelivery, parse_delivery
from .resample import PushResampler
from .segmenter import SAMPLE_RATE, Segmenter, vad_speech_ranges
from .source import LIVE_SCHEMES, FleetPcmStream, LocalPcmStream, PushPcmStream
from .sound_lane import SoundLane

logger = logging.getLogger(__name__)

READ_BYTES = 8000  # 0.25 s of 16 kHz mono PCM16
EVENT_HISTORY = 500
KEEP_ENDED_SECONDS = 300.0


class LiveError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass
class LiveConfig:
    source_hosts: list = field(default_factory=list)  # fnmatch patterns; empty disables live sessions
    max_sessions: int = 2
    requires: list = field(default_factory=list)  # fleet capabilities, e.g. ["net:mediamtx"]
    reconnect_seconds: float = 120.0
    max_lag_seconds: float = 30.0
    max_segment_seconds: float = 10.0
    pause_seconds: float = 0.6
    carry_chars: int = 200
    read_timeout: float = 120.0
    clock_drift_seconds: float = 1.0
    default_delay_seconds: float = 0.0
    max_delay_seconds: float = 120.0
    push_hosts: list = field(default_factory=list)  # fnmatch patterns of push-delivery receivers; empty refuses push mode
    min_segment_seconds: float = 0.8  # shorter segments are dropped before transcription (one-word blips)
    no_speech_prob: float = 0.6  # with avg_logprob below, a result that every segment marks as silence is dropped
    min_avg_logprob: float = -1.0
    drop_phrases: list = field(default_factory=lambda: list(DEFAULT_DROP_PHRASES))  # whole-text matches only
    sound_enabled: bool = False  # AUDITOR_STT_SOUND: publish `sound` events from the sound classifier
    sound_window_seconds: float = 0.96  # classifier window (YAMNet hop)

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env

        def split(name):
            return [part.strip() for part in env.get(name, "").split(",") if part.strip()]

        config = cls(
            source_hosts=[host.lower() for host in split("AUDITOR_STT_LIVE_SOURCE_HOSTS")],
            requires=split("AUDITOR_STT_LIVE_REQUIRES"),
            push_hosts=[host.lower() for host in split("AUDITOR_STT_LIVE_PUSH_HOSTS")],
        )
        config.sound_enabled = str(env.get("AUDITOR_STT_SOUND", "")).strip().lower() in ("1", "on", "true", "yes")
        if env.get("AUDITOR_STT_LIVE_DROP_PHRASES") is not None:
            # Set (even empty) replaces the default list; comma-separated, phrases may hold spaces.
            config.drop_phrases = [part.strip() for part in env["AUDITOR_STT_LIVE_DROP_PHRASES"].split(",") if part.strip()]
        for name, attr, cast in (
            ("AUDITOR_STT_MAX_LIVE_SESSIONS", "max_sessions", int),
            ("AUDITOR_STT_LIVE_RECONNECT_SECONDS", "reconnect_seconds", float),
            ("AUDITOR_STT_LIVE_MAX_LAG_SECONDS", "max_lag_seconds", float),
            ("AUDITOR_STT_LIVE_MAX_SEGMENT_SECONDS", "max_segment_seconds", float),
            ("AUDITOR_STT_LIVE_PAUSE_SECONDS", "pause_seconds", float),
            ("AUDITOR_STT_LIVE_READ_TIMEOUT", "read_timeout", float),
            ("AUDITOR_STT_LIVE_CLOCK_DRIFT_SECONDS", "clock_drift_seconds", float),
            ("AUDITOR_STT_LIVE_DELAY_SECONDS", "default_delay_seconds", float),
            ("AUDITOR_STT_LIVE_MAX_DELAY_SECONDS", "max_delay_seconds", float),
            ("AUDITOR_STT_LIVE_MIN_SEGMENT_SECONDS", "min_segment_seconds", float),
            ("AUDITOR_STT_LIVE_NO_SPEECH_PROB", "no_speech_prob", float),
            ("AUDITOR_STT_LIVE_MIN_AVG_LOGPROB", "min_avg_logprob", float),
        ):
            if env.get(name):
                setattr(config, attr, cast(env[name]))
        return config


def check_source(url, hosts):
    """Validate a source URL: rtsp/srt only, host on the allow-list."""
    parts = urlsplit(url or "")
    if parts.scheme.lower() not in LIVE_SCHEMES or not parts.hostname:
        raise LiveError(422, f"source must be an {'/'.join(s + '://' for s in LIVE_SCHEMES)} URL")
    if not hosts:
        raise LiveError(403, "Live sessions are not enabled (set AUDITOR_STT_LIVE_SOURCE_HOSTS)")
    host = parts.hostname.lower()
    if not any(fnmatch.fnmatch(host, pattern) for pattern in hosts):
        raise LiveError(403, "source host is not allowed")


class LiveSession:
    def __init__(self, manager, session_id, source, language, prompt, client_ref, delay_seconds=0.0, preroll=None, preroll_start_ms=None, delivery=None, input_mode="pull"):
        self.manager = manager
        self.id = session_id
        self.source = source
        self.input_mode = input_mode
        self.language = language
        self.prompt = prompt
        self.client_ref = client_ref
        self.delay_seconds = delay_seconds
        self._preroll = preroll
        self._preroll_start_wall = preroll_start_ms / 1000.0 if preroll_start_ms is not None else None
        self.state = "starting"
        self.reason = None
        self.created = manager.now()
        self._timeline_origin = self.created
        self.ended_at = None
        self.transcripts = 0
        # Optional: (capture end ms, sent ms) per push POST, to tell when the sound of an utterance was sent.
        self._sent_log: deque = deque(maxlen=200)
        self._dropped = {"short": 0, "no_speech": 0, "blocklist": 0, "busy": 0, "lag": 0}
        self.attempt = 0
        self.events = deque(maxlen=EVENT_HISTORY)
        self._counter = 0
        self._subscribers = []
        self._stop = threading.Event()
        self._stream = None
        self._push_stream = PushPcmStream() if input_mode == "push" else None
        self._resampler = None  # made by push_audio_format for senders that are not 16 kHz mono
        self._queue = None
        self._out = None
        self._loop = None
        self._tasks = []
        self._scrub = _scrubber(source) if source else (lambda s: s)
        self._first_wall = None
        self._delivery = delivery  # parsed push settings (holds the token) or None: SSE only
        self._push = None
        self._sound_lane = None  # created in start(): classifies all audio, see sound_lane.py

    # --- public ----------------------------------------------------------

    def info(self):
        return {
            "id": self.id,
            "status": self.state,
            "reason": self.reason,
            "client_ref": self.client_ref,
            "language": self.language,
            "delay_seconds": self.delay_seconds,
            "transcripts": self.transcripts,
            "dropped": dict(self._dropped),
            "attempts": self.attempt,
            "created": iso(self.created),
            "ended": iso(self.ended_at) if self.ended_at else None,
            "delivery": (
                {"mode": "push", "host": self._delivery["host"], **(self._push.stats() if self._push else {})}
                if self._delivery
                else {"mode": "sse"}
            ),
        }

    @property
    def finished(self):
        return self.state == "ended"

    def subscribe(self, last_event_id=None):
        """An asyncio.Queue of (id, type, data); replays events after `last_event_id`, None marks the end."""
        queue = asyncio.Queue()
        for event in self.events:
            if last_event_id is None or event[0] > last_event_id:
                queue.put_nowait(event)
        if self.finished:
            queue.put_nowait(None)
        else:
            self._subscribers.append(queue)
        return queue

    def unsubscribe(self, queue):
        if queue in self._subscribers:
            self._subscribers.remove(queue)

    def start(self):
        self._loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue()
        self._out = asyncio.Queue()
        if self._delivery:
            self._push = PushDelivery(
                self.id, self._delivery["url"], self._delivery["token"], self._delivery["host"],
                transport=self.manager.push_transport,
            )
            self._push.start()
        if self.manager.config.sound_enabled and self.manager.sound_classifier is not None:
            self._sound_lane = SoundLane(
                self.manager.sound_classifier,
                window_samples=int(self.manager.config.sound_window_seconds * SAMPLE_RATE),
                sample_rate=SAMPLE_RATE,
                now=self.manager.now,
                post=lambda event: self._post(self._publish_sound, event),
                name=f"auditor-sound-{self.id}",
            )
        self._tasks = [
            asyncio.create_task(self._run()),
            asyncio.create_task(self._transcribe()),
            asyncio.create_task(self._deliver()),
        ]
        self._publish("status", {"state": "starting"})

    async def stop(self, reason="stopped"):
        self._stop.set()
        self._close_stream()
        if self.reason is None:
            self.reason = reason
        for task in self._tasks:
            if task is not asyncio.current_task():
                task.cancel()
        for task in self._tasks:
            if task is not asyncio.current_task():
                try:
                    await task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
        await self._close_sound_lane()
        if self._push is not None:
            await self._push.close()
        self._end()

    async def _close_sound_lane(self):
        if self._sound_lane is not None:
            await asyncio.to_thread(self._sound_lane.close)

    # --- events ----------------------------------------------------------

    def _publish_sound(self, event):
        self._publish("sound", {"event": event["type"], "tag": event["tag"], "label": bracket(event["tag"]), "at": iso(event["at"])})

    def _publish(self, kind, data):
        self._counter += 1
        event = (self._counter, kind, data)
        self.events.append(event)
        for queue in list(self._subscribers):
            queue.put_nowait(event)

    def _post(self, fn, *args):
        """Run `fn` on the event loop from the reader thread."""
        try:
            self._loop.call_soon_threadsafe(fn, *args)
        except RuntimeError:  # loop closed during shutdown
            pass

    def _end(self):
        if self.finished:
            return
        self.state = "ended"
        self.ended_at = self.manager.now()
        self._publish("status", {"state": "ended", "reason": self.reason or "stopped"})
        for queue in self._subscribers:
            queue.put_nowait(None)
        self._subscribers.clear()

    # --- the stream ------------------------------------------------------

    def push_audio(self, data: bytes, capture_ms: float | None = None, sent_ms: float | None = None) -> bool:
        if self._push_stream is None or self.finished or self._stop.is_set():
            return False
        if capture_ms is not None and sent_ms is not None and data:
            # PCM 16 kHz S16LE: 32 bytes per millisecond.
            self._sent_log.append((capture_ms + len(data) / 32, sent_ms))
        return self._push_stream.write(data, capture_ms)

    def push_audio_format(self, data: bytes, in_rate: int, channels: int, capture_ms: float | None = None, sent_ms: float | None = None) -> bool:
        """Push PCM in another format: convert it to 16 kHz mono, then push as usual."""
        if self._push_stream is None or self.finished or self._stop.is_set():
            return False
        resampler = self._resampler
        if resampler is None or resampler.in_rate != in_rate or resampler.channels != channels:
            resampler = self._resampler = PushResampler(in_rate, channels)
        pcm, pcm_capture_ms = resampler.process(data, capture_ms)
        if not pcm:
            return True  # accepted: the filter is still filling
        return self.push_audio(pcm, pcm_capture_ms, sent_ms)

    def _sent_at(self, capture_end_ms: float) -> float | None:
        """When the first POST covering this capture time was sent by the client, or None."""
        for end_ms, sent_ms in list(self._sent_log):
            if end_ms >= capture_end_ms:
                return sent_ms
        return None

    def finish_audio(self) -> None:
        if self._push_stream is not None:
            self._push_stream.finish()

    def _close_stream(self):
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                logger.warning("Closing the live stream of %s failed", self.id)

    async def _run(self):
        deadline_start = None
        backoff = 1.0
        try:
            while not self._stop.is_set():
                self.attempt += 1
                received = await asyncio.to_thread(self._read_attempt)
                if self._stop.is_set() or self.input_mode == "push":
                    break
                if received:
                    deadline_start, backoff = None, 1.0
                if deadline_start is None:
                    deadline_start = time.monotonic()
                if time.monotonic() - deadline_start >= self.manager.config.reconnect_seconds:
                    self.reason = "source_lost"
                    self._publish("error", {"message": "the stream could not be reached again"})
                    break
                self.state = "reconnecting"
                self._publish("status", {"state": "reconnecting", "attempt": self.attempt})
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 10.0)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Live session %s failed", self.id)
            self.reason = "error"
            self._publish("error", {"message": self._scrub(f"{type(exc).__name__}")})
        finally:
            await self._queue.put(None)
        # Let the transcriber finish what it has and the delay run out, then close the session.
        await asyncio.shield(self._tasks[1])
        await asyncio.shield(self._tasks[2])
        await self._close_sound_lane()
        if self._push is not None:
            await self._push.close()
        self._end()

    def _read_attempt(self):
        """Blocking: one connection to the stream. Returns the number of samples received."""
        clock = WallClock(SAMPLE_RATE, now=self.manager.now, drift_limit=self.manager.config.clock_drift_seconds)
        segmenter = Segmenter(
            SAMPLE_RATE,
            max_seconds=self.manager.config.max_segment_seconds,
            pause_seconds=self.manager.config.pause_seconds,
            speech_ranges=self.manager.speech_ranges,
        )
        try:
            stream = self._push_stream if self.input_mode == "push" else self.manager.open_stream(self.source, self.id, self.attempt)
        except Exception as exc:  # noqa: BLE001 - reported, then retried until the reconnect window ends
            self._post(self._publish, "error", {"message": self._scrub(str(exc) or type(exc).__name__)})
            return 0
        self._stream = stream
        if self._stop.is_set():
            self._close_stream()
            return 0
        preroll = self._preroll
        # Do not consume pre-roll until a live source has opened successfully;
        # if the first connection fails, the next attempt can still use it.
        if preroll is not None:
            self._preroll = None
        preroll_samples = len(preroll) // 2 if preroll else 0
        total = preroll_samples
        # Read live PCM concurrently with pre-roll segmentation. The bounded
        # FIFO prevents a slow pre-roll from allowing unlimited memory growth.
        live_chunks = thread_queue.Queue(maxsize=128)  # 32 seconds at READ_BYTES per chunk
        reader_done = threading.Event()
        buffer_overflow = threading.Event()
        preroll_start_wall = self._preroll_start_wall
        if self._sound_lane is not None:
            self._sound_lane.discard_pending()  # a new connection restarts the clock
        preroll_boundary_wall = (
            preroll_start_wall + preroll_samples / SAMPLE_RATE
            if preroll_samples and preroll_start_wall is not None
            else self.manager.now() if preroll_samples else None
        )
        reader_error = []

        def pump_live_pcm():
            try:
                while not self._stop.is_set():
                    data = stream.read(READ_BYTES)
                    if not data:
                        break
                    data = data[: len(data) // 2 * 2]
                    if not data:
                        continue
                    # Push senders may stamp the audio; the pull reader has no capture time.
                    item = (data, getattr(stream, "last_capture_ms", None) if self.input_mode == "push" else None)
                    while not self._stop.is_set():
                        try:
                            live_chunks.put(item, timeout=0.1)
                            break
                        except thread_queue.Full:
                            buffer_overflow.set()
                            break
                    if buffer_overflow.is_set():
                        break
            except Exception as exc:  # noqa: BLE001
                reader_error.append(exc)
            finally:
                reader_done.set()
                while not self._stop.is_set():
                    try:
                        live_chunks.put(None, timeout=0.1)
                        break
                    except thread_queue.Full:
                        continue

        reader = threading.Thread(target=pump_live_pcm, name=f"auditor-live-reader-{self.id}", daemon=True)
        reader.start()
        try:
            if preroll_samples:
                # Segment pre-roll first, then anchor and enqueue it. All samples
                # use the same segmenter/sample timeline as the live stream.
                preroll_segments = []
                for offset in range(0, len(preroll), READ_BYTES):
                    if self._stop.is_set():
                        break
                    data = preroll[offset : offset + READ_BYTES]
                    data = data[: len(data) // 2 * 2]
                    samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
                    preroll_segments.extend(segmenter.feed(samples))
                if not self._stop.is_set():
                    # Prefer the sender's capture-time anchor. Older clients omit it,
                    # in which case retain the legacy approximation at session start.
                    clock.anchor(preroll_samples, preroll_boundary_wall)
                    # Relative transcript offsets start at the beginning of the
                    # supplied audio timeline, not at the later HTTP request time.
                    self._timeline_origin = preroll_boundary_wall - preroll_samples / SAMPLE_RATE
                    for segment in preroll_segments:
                        self._hand_over(clock, segment)
                    self._post(self._set_running)
            while not self._stop.is_set():
                try:
                    data = live_chunks.get(timeout=0.1)
                except thread_queue.Empty:
                    if reader_done.is_set():
                        break
                    continue
                if data is None:
                    break
                data, capture_ms = data
                samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
                before = total
                total += len(samples)
                if total == len(samples) and not clock.anchored:
                    self._post(self._set_running)
                if capture_ms is not None:
                    drift = clock.sync(before, capture_ms / 1000.0)
                else:
                    drift = clock.check(
                        total,
                        caught_up=live_chunks.empty() and len(data) == READ_BYTES and self._queue.qsize() == 0,
                    )
                if drift is not None:
                    self._post(self._publish, "status", {"state": "clock_reset", "drift_seconds": round(drift, 3)})
                if self._sound_lane is not None:
                    # The whole stream, not only the speech segments: music, bells and applause reach the classifier.
                    self._sound_lane.feed(samples, clock.time_of(total - len(samples)))
                for segment in segmenter.feed(samples):
                    self._hand_over(clock, segment)
            if buffer_overflow.is_set():
                self._post(self._publish, "status", {"state": "dropped", "reason": "live_buffer_overflow"})
            if reader_error:
                raise reader_error[0]
            tail = segmenter.flush() if not self._stop.is_set() else None
            if tail is not None:
                self._hand_over(clock, tail)
        finally:
            self._close_stream()
        return total

    def _set_running(self):
        if self.state != "ended":
            self.state = "running"
            self._publish("status", {"state": "running", "attempt": self.attempt})

    def _hand_over(self, clock, segment):
        wall_start = clock.time_of(segment.start_sample)
        wall_end = clock.time_of(segment.end_sample)
        sent_ms = self._sent_at(wall_end * 1000.0)
        self._post(self._queue.put_nowait, (self.manager.now(), segment.samples, wall_start, wall_end, sent_ms))

    # --- the model -------------------------------------------------------

    async def _transcribe(self):
        previous = ""
        manager = self.manager
        while True:
            item = await self._queue.get()
            if item is None:
                await self._out.put(None)
                return
            queued, samples, wall_start, wall_end, sent_ms = item
            if manager.now() - queued > manager.config.max_lag_seconds:
                self._dropped["lag"] += 1
                self._publish("status", {"state": "dropped", "wall_start": iso(wall_start), "wall_end": iso(wall_end)})
                continue
            if too_short(wall_start, wall_end, manager.config.min_segment_seconds):
                self._dropped["short"] += 1
                self._publish("status", {"state": "dropped", "reason": "short", "wall_start": iso(wall_start), "wall_end": iso(wall_end)})
                continue
            host = manager.host_getter()
            started = manager.now()
            try:
                result = await manager.queue.run(
                    host.transcribe_array,
                    samples,
                    self.language,
                    prompt=carry_prompt(self.prompt, previous, manager.config.carry_chars),
                    vad=False,
                    condition_on_previous_text=False,
                    word_timestamps=False,
                )
            except QueueFullError:
                self._dropped["busy"] += 1
                self._publish("status", {"state": "dropped", "reason": "busy", "wall_start": iso(wall_start), "wall_end": iso(wall_end)})
                continue
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - one bad segment must not end the session
                logger.warning("Live segment failed: %s", type(exc).__name__)
                self._publish("error", {"message": f"transcription failed ({type(exc).__name__})"})
                continue
            done = manager.now()
            text = (result.get("text") or "").strip()
            if not text:
                continue
            cfg = manager.config
            if no_speech(result.get("segments") or [], cfg.no_speech_prob, cfg.min_avg_logprob):
                self._dropped["no_speech"] += 1
                self._publish("status", {"state": "dropped", "reason": "no_speech", "wall_start": iso(wall_start), "wall_end": iso(wall_end)})
                continue
            if blocklisted(text, cfg.drop_phrases):
                self._dropped["blocklist"] += 1
                self._publish("status", {"state": "dropped", "reason": "blocklist", "wall_start": iso(wall_start), "wall_end": iso(wall_end)})
                continue
            previous = f"{previous} {text}"[-1000:]
            self.transcripts += 1
            await self._out.put(
                (
                    wall_end + self.delay_seconds,
                    {
                        "sequence": self.transcripts,
                        "text": text,
                        "language": result.get("language") or self.language,
                        "start": round(wall_start - self._timeline_origin, 3),
                        "end": round(wall_end - self._timeline_origin, 3),
                        "wall_start": iso(wall_start),
                        "wall_end": iso(wall_end),
                        "delay_seconds": self.delay_seconds,
                        # Optional. Durations measured on this machine only (no clock offset needed).
                        "timing": {
                            "queue_ms": round((started - queued) * 1000),
                            "transcribe_ms": round((done - started) * 1000),
                        },
                        # Optional. The client's own clock (epoch ms) when the POST holding this utterance's last sound was sent.
                        "sent_to_auditor_ms": sent_ms,
                    },
                )
            )

    async def _deliver(self):
        """Publish transcripts in order, each no earlier than its release time (wall_end + delay)."""
        while True:
            item = await self._out.get()
            if item is None:
                return
            release, data = item
            while self.delay_seconds > 0:
                remaining = release - self.manager.now()
                if remaining <= 0:
                    break
                await asyncio.sleep(min(remaining, 0.25))
            self._publish("transcript", data)
            if self._push is not None:
                self._push.submit(data)


class LiveManager:
    def __init__(
        self,
        config,
        host_getter,
        queue,
        *,
        fleet=None,
        fleet_fallback=True,
        stream_factory=None,
        speech_ranges=None,
        now=time.time,
        push_transport=None,
        sound_classifier=None,
    ):
        self.config = config
        self.host_getter = host_getter
        self.queue = queue
        self.fleet = fleet
        self.fleet_fallback = fleet_fallback
        self._stream_factory = stream_factory
        self.speech_ranges = speech_ranges or vad_speech_ranges
        self.now = now
        self.push_transport = push_transport  # httpx transport override for push delivery (tests)
        self.sound_classifier = sound_classifier  # object with .labels and .scores(window); None = no sound events
        if config.sound_enabled and sound_classifier is None:
            logger.warning("AUDITOR_STT_SOUND is on but no sound classifier is loaded; no sound events will be sent")
        self.sessions = {}

    # --- sessions --------------------------------------------------------

    def create(self, source, language, prompt=None, client_ref=None, delay_seconds=None, *, preroll=None, preroll_start_ms=None, delivery=None, input_mode=None):
        mode = input_mode or ("push" if source in (None, "", "pcm://push") else "pull")
        if mode not in ("pull", "push"):
            raise LiveError(422, "input_mode must be 'pull' or 'push'")
        if mode == "pull":
            check_source(source, self.config.source_hosts)
        else:
            source = source or "pcm://push"
        delivery = parse_delivery(delivery, self.config.push_hosts, lambda message: LiveError(422, message))
        if delay_seconds is None:
            delay_seconds = self.config.default_delay_seconds
        if not 0 <= delay_seconds <= self.config.max_delay_seconds:
            raise LiveError(422, f"delay_seconds must be between 0 and {self.config.max_delay_seconds:g}")
        self._purge()
        if len(self.active_sessions()) >= self.config.max_sessions:
            raise LiveError(429, f"At most {self.config.max_sessions} live sessions at a time")
        session = LiveSession(
            self, uuid.uuid4().hex[:16], source, language, prompt, client_ref, delay_seconds,
            preroll=preroll, preroll_start_ms=preroll_start_ms, delivery=delivery, input_mode=mode,
        )
        self.sessions[session.id] = session
        session.start()
        return session

    def active_sessions(self):
        return [s for s in self.sessions.values() if not s.finished]

    def get(self, session_id):
        return self.sessions.get(session_id)

    def _purge(self):
        cutoff = self.now() - KEEP_ENDED_SECONDS
        for key in [k for k, s in self.sessions.items() if s.finished and s.ended_at < cutoff]:
            del self.sessions[key]

    async def shutdown(self):
        for session in list(self.sessions.values()):
            if not session.finished:
                await session.stop("shutdown")

    # --- sources ---------------------------------------------------------

    def open_stream(self, source, session_id, attempt):
        """Blocking. Fleet first (when configured), the local ffmpeg when the fleet is unavailable and fallback is on."""
        if self._stream_factory is not None:
            return self._stream_factory(source, session_id, attempt)
        if self.fleet is not None:
            try:
                return FleetPcmStream(
                    self.fleet,
                    f"auditor-live-{session_id}-{attempt}",
                    source,
                    requires=self.config.requires,
                    read_timeout=self.config.read_timeout,
                )
            except FleetUnavailableError:
                if not self.fleet_fallback:
                    raise
                logger.warning("Fleet unavailable for live session %s; running ffmpeg locally", session_id)
        return LocalPcmStream(source)
