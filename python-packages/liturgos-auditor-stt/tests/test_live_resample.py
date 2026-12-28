"""Live push in another sample rate or channel count is converted to 16 kHz mono."""

import numpy as np
import pytest

from auditor_stt.serve.live.resample import PushResampler


def s16(samples):
    return (np.clip(samples, -1, 1) * 32767).astype("<i2")


def interleave(mono, channels):
    return np.repeat(mono[:, None], channels, axis=1).reshape(-1)


def run(resampler, blocks):
    outs, captures = [], []
    for data, capture_ms in blocks:
        out, capture = resampler.process(data, capture_ms)
        outs.append(np.frombuffer(out, dtype="<i2"))
        captures.append((capture, len(out) // 2))
    return np.concatenate(outs), captures


def split(array, parts):
    edges = np.linspace(0, len(array), parts + 1).astype(int)
    return [array[a:b] for a, b in zip(edges[:-1], edges[1:])]


def test_16k_mono_passes_through_unchanged():
    x = s16(0.3 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000))
    out, capture = PushResampler(16000, 1).process(x.tobytes(), 5.0)
    assert np.array_equal(np.frombuffer(out, dtype="<i2"), x[: len(out) // 2])
    assert capture == 5.0


def test_48k_stereo_becomes_16k_mono_at_the_same_level():
    rate = 48000
    t = np.arange(rate * 2) / rate
    tone = 0.5 * np.sin(2 * np.pi * 1000 * t)
    stereo = interleave(s16(tone), 2)
    blocks = [(part.tobytes(), None) for part in split(stereo, 8)]
    out, _ = run(PushResampler(rate, 2), blocks)
    assert abs(len(out) - len(t) // 3) < 40  # the filter holds back a few samples
    steady = out[400:].astype(np.float64) / 32768
    assert np.sqrt(np.mean(steady**2)) == pytest.approx(np.sqrt(np.mean(tone[1000:] ** 2)), rel=0.02)


def test_content_above_the_new_nyquist_is_removed_not_folded_back():
    rate = 48000
    t = np.arange(rate * 2) / rate
    high = s16(0.5 * np.sin(2 * np.pi * 10000 * t))  # 10 kHz would alias to 6 kHz at 16 kHz
    blocks = [(part.tobytes(), None) for part in split(high, 8)]
    out, _ = run(PushResampler(rate, 1), blocks)
    steady = out[400:].astype(np.float64) / 32768
    assert np.sqrt(np.mean(steady**2)) < 0.005


def test_output_timeline_follows_the_sender_clock():
    rate = 48000
    t = np.arange(rate * 2) / rate
    mono = s16(0.3 * np.sin(2 * np.pi * 220 * t))
    blocks = [(part.tobytes(), 1000.0 + start * 1000.0 / rate) for part, start in zip(split(mono, 8), np.linspace(0, len(mono), 9)[:-1].astype(int))]
    resampler = PushResampler(rate, 1)
    position = 0
    for data, capture_ms in blocks:
        out, capture = resampler.process(data, capture_ms)
        if out:
            assert capture == pytest.approx(1000.0 + position / 16.0, abs=1e-6)
        position += len(out) // 2


def test_a_gap_in_the_sender_clock_starts_a_new_time_base():
    rate = 48000
    mono = s16(0.3 * np.sin(2 * np.pi * 220 * np.arange(rate) / rate))
    resampler = PushResampler(rate, 1)
    first, _ = resampler.process(mono[:24000].tobytes(), 1000.0)
    # 1.5 s later on the sender's clock: a new time base starts at that capture time.
    second, capture = resampler.process(mono[24000:].tobytes(), 1000.0 + 500.0 + 1000.0)
    assert len(first) > 0 and len(second) > 0
    assert capture == pytest.approx(2500.0)


def test_a_body_without_capture_times_is_converted_without_timestamps():
    mono = s16(0.3 * np.sin(2 * np.pi * 220 * np.arange(48000) / 48000))
    out, captures = run(PushResampler(48000, 1), [(part.tobytes(), None) for part in split(mono, 4)])
    assert len(out) > 15000
    assert all(capture is None for capture, _ in captures)


def test_rejects_a_partial_frame_and_unsupported_formats():
    with pytest.raises(ValueError):
        PushResampler(48000, 2).process(b"\x00" * 6)
    with pytest.raises(ValueError):
        PushResampler(8000, 1)
    with pytest.raises(ValueError):
        PushResampler(48000, 3)
