"""Sound lane: classifies all incoming audio in windows, independent of speech segments."""

import threading

import numpy as np

from auditor_stt.serve.live.sound_lane import SoundLane

RATE = 16000
WINDOW = int(0.96 * RATE)


class LoudClassifier:
    """Scores 'Pipe organ' high for loud windows and 'Applause' for others, without any speech."""

    labels = ["Pipe organ", "Applause", "Speech"]

    def __init__(self):
        self.calls = 0

    def scores(self, window):
        self.calls += 1
        loud = float(np.sqrt(np.mean(np.asarray(window) ** 2))) > 0.1
        return [0.9, 0.0, 0.0] if loud else [0.0, 0.0, 0.0]


def tone(seconds, amplitude=0.3):
    t = np.arange(int(seconds * RATE)) / RATE
    return (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def run_lane(lane, samples, block=4000, wall=1000.0, paced=True):
    """Feeds like a live stream. Paced: each block waits until the worker has taken the last one (no drops)."""
    import time

    for i in range(0, len(samples), block):
        lane.feed(samples[i : i + block], wall + i / RATE)
        if not paced:
            continue
        for _ in range(400):
            if lane._queue.qsize() == 0:
                break
            time.sleep(0.005)


def test_music_without_speech_produces_sound_events():
    events = []
    classifier = LoudClassifier()
    lane = SoundLane(classifier, window_samples=WINDOW, sample_rate=RATE, now=lambda: 0.0, post=events.append)
    run_lane(lane, tone(4.0))  # 4 s of organ-like tone, no speech anywhere
    lane.close()
    assert classifier.calls == int(4.0 * RATE) // WINDOW
    starts = [e for e in events if e["type"] == "start"]
    assert [e["tag"] for e in starts] == ["Urut"]
    # The tag holds 1.5 s before it starts, measured from the first window's wall time.
    assert starts[0]["at"] >= 1000.0


def test_window_times_follow_the_stream_timeline():
    seen = []

    class Recorder(LoudClassifier):
        def scores(self, window):
            seen.append(1)
            return super().scores(window)

    events = []
    lane = SoundLane(Recorder(), window_samples=WINDOW, sample_rate=RATE, now=lambda: 0.0, post=events.append)
    run_lane(lane, tone(3.0), block=4000, wall=500.0)
    lane.close()
    # Loud from the start: a start event lands at the first window's wall time (500.0).
    assert events[0]["type"] == "start" and events[0]["at"] == 500.0


def test_partial_window_waits_for_more_audio():
    classifier = LoudClassifier()
    lane = SoundLane(classifier, window_samples=WINDOW, sample_rate=RATE, now=lambda: 0.0, post=lambda e: None)
    lane.feed(tone(0.5), 0.0)
    lane.close()
    assert classifier.calls == 0


def test_discard_pending_drops_the_partial_window():
    classifier = LoudClassifier()
    lane = SoundLane(classifier, window_samples=WINDOW, sample_rate=RATE, now=lambda: 0.0, post=lambda e: None)
    lane.feed(tone(0.5), 0.0)
    lane.discard_pending()
    lane.feed(tone(0.5), 50.0)  # would have completed a window without the discard
    lane.close()
    assert classifier.calls == 0


def test_a_slow_classifier_never_blocks_the_feeder():
    release = threading.Event()

    class Blocking(LoudClassifier):
        def scores(self, window):
            release.wait(5)
            return super().scores(window)

    lane = SoundLane(Blocking(), window_samples=WINDOW, sample_rate=RATE, now=lambda: 0.0, post=lambda e: None)
    done = threading.Event()

    def feed():
        run_lane(lane, tone(60.0), paced=False)  # about 62 windows: far more than the queue holds
        done.set()

    feeder = threading.Thread(target=feed)
    feeder.start()
    assert done.wait(3), "feeding must not wait for the classifier"
    assert lane.dropped > 0
    release.set()
    feeder.join(5)
    lane.close()


def test_close_flushes_active_tags():
    events = []
    lane = SoundLane(LoudClassifier(), window_samples=WINDOW, sample_rate=RATE, now=lambda: 77.0, post=events.append)
    run_lane(lane, tone(4.0))
    lane.close()
    assert events[-1]["type"] == "end" and events[-1]["at"] == 77.0


def test_a_failing_window_is_skipped():
    class Broken(LoudClassifier):
        def scores(self, window):
            raise RuntimeError("model gone")

    lane = SoundLane(Broken(), window_samples=WINDOW, sample_rate=RATE, now=lambda: 0.0, post=lambda e: None)
    run_lane(lane, tone(2.0))
    lane.close()
    assert lane.classified == 0
    lane.close()  # idempotent


def test_a_backlog_keeps_the_newest_windows_not_the_oldest():
    """A label must not wait behind a long queue: after a stall, the newest windows are the ones classified."""
    release = threading.Event()
    seen = []

    class Recording(LoudClassifier):
        def scores(self, window):
            release.wait(5)
            seen.append(float(window[0]))  # marks the window
            return super().scores(window)

    lane = SoundLane(Recording(), window_samples=WINDOW, sample_rate=RATE, now=lambda: 0.0, post=lambda e: None)
    # 20 windows, each tagged by its first sample value (1..20 scaled into a small range)
    windows = [np.full(WINDOW, (i + 1) / 100.0, dtype=np.float32) for i in range(20)]
    for w in windows:
        lane._submit(w, 0.0)
    release.set()
    lane.close()
    assert lane.dropped > 0
    assert len(seen) <= 3, "only the in-flight window and the newest waiting ones are classified"
    assert seen[-1] == np.float32(20 / 100.0), "the newest window is classified last"


def test_a_gap_in_the_audio_does_not_move_sound_stamps_off_the_capture_clock():
    """Audio missing from the stream (a gap) must not make sound labels older than the speech clock says.

    Session feeds the lane with clock.time_of(...), and the clock is pinned to the sender's capture stamps.
    After a 6 s gap the capture clock moves on; the lane has to follow it, or sound stamps drift early.
    """
    from auditor_stt.serve.live.clock import WallClock

    events = []
    clock = WallClock(RATE, now=lambda: 0.0, drift_limit=1.0)
    lane = SoundLane(LoudClassifier(), window_samples=WINDOW, sample_rate=RATE, now=lambda: 0.0, post=events.append)

    delivered = 0  # samples the session has read (the stream position)

    def deliver(samples, capture_wall):
        nonlocal delivered
        clock.sync(delivered, capture_wall)  # as session.py does for every chunk with capture stamps
        lane.feed(samples, clock.time_of(delivered))
        delivered += len(samples)
        import time

        for _ in range(400):
            if lane._queue.qsize() == 0:
                break
            time.sleep(0.005)

    quiet = np.zeros(int(4.0 * RATE) + 4000, dtype=np.float32)  # 4.25 s of silence, delivered
    deliver(quiet, 1000.0)
    # True time now 1010 s: the next 6 s of the stream never arrived (gap), then the organ starts at 1010 s.
    onset_wall = 1010.0
    onset_sample = delivered
    tone_samples = tone(4.0)
    for i in range(0, len(tone_samples), 4000):
        deliver(tone_samples[i : i + 4000], onset_wall + i / RATE)
    lane.close()

    starts = [e for e in events if e["type"] == "start"]
    assert starts, "the organ must be reported"
    expected_onset = clock.time_of(onset_sample)
    assert abs(expected_onset - onset_wall) < 0.1
    assert abs(starts[0]["at"] - expected_onset) < 0.1, (
        f"sound stamped at {starts[0]['at']:.2f}, the capture clock says {expected_onset:.2f}"
    )
