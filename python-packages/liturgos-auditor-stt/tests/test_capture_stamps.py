"""Capture-time stamps from a push sender (PiVoice x-capture-ms): clock sync and gap-aware reads."""

from auditor_stt.serve.live.clock import WallClock
from auditor_stt.serve.live.source import PushPcmStream

RATE = 16000


def pcm(ms):
    """Silence of `ms` milliseconds as S16LE bytes."""
    return bytes(int(ms * 32))


def test_sync_first_stamp_anchors_without_reporting_a_jump():
    clock = WallClock(RATE, now=lambda: 0.0)
    assert clock.sync(0, 1000.0) is None
    assert clock.time_of(RATE) == 1001.0


def test_sync_keeps_the_sender_timeline_when_stamps_agree():
    clock = WallClock(RATE, now=lambda: 0.0)
    clock.sync(0, 1000.0)
    # 250 ms later, stamped 250 ms later: no move, and rounding noise (<2 ms) does not count
    assert clock.sync(4000, 1000.25 + 0.001) is None
    assert abs(clock.time_of(4000) - 1000.25) < 0.002


def test_sync_moves_on_a_gap_and_reports_it():
    clock = WallClock(RATE, now=lambda: 0.0)
    clock.sync(0, 1000.0)
    jump = clock.sync(4000, 1000.25 + 0.5)  # 500 ms of audio missing on the sender side
    assert round(jump, 3) == 0.5
    assert abs(clock.time_of(4000) - 1000.75) < 1e-9


def test_read_reports_capture_time_of_first_returned_sample():
    stream = PushPcmStream()
    stream.write(pcm(250), capture_ms=5000.0)
    data = stream.read(len(pcm(250)))
    assert data == pcm(250)
    assert stream.last_capture_ms == 5000.0


def test_read_joins_contiguous_pieces_and_stops_at_a_gap():
    stream = PushPcmStream()
    stream.write(pcm(100), capture_ms=5000.0)
    stream.write(pcm(100), capture_ms=5100.0)   # contiguous with the first
    stream.write(pcm(100), capture_ms=6000.0)   # 800 ms gap
    first = stream.read(len(pcm(250)))
    assert first == pcm(200)                    # stops at the gap, does not smear it
    assert stream.last_capture_ms == 5000.0
    second = stream.read(len(pcm(250)))
    assert second == pcm(100)
    assert stream.last_capture_ms == 6000.0


def test_partial_piece_keeps_its_time_for_the_rest():
    stream = PushPcmStream()
    stream.write(pcm(300), capture_ms=2000.0)
    stream.read(len(pcm(100)))
    stream.read(len(pcm(100)))
    assert stream.last_capture_ms == 2100.0  # the second read starts 100 ms into the piece


def test_pieces_without_capture_time_read_as_before():
    stream = PushPcmStream()
    stream.write(pcm(100))
    stream.write(pcm(100))
    assert stream.read(len(pcm(250))) == pcm(200)
    assert stream.last_capture_ms is None
