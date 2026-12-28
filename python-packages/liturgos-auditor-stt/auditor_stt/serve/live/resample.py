"""Turn a live push's PCM into 16 kHz mono S16LE, the format the live models take.

A push that sends 16 kHz mono never comes here. A sender with another sample rate or
channel count says so per request with the x-sample-rate and x-channels headers.

The resampler keeps its state between requests, so a stream of blocks gives the same
samples as one long block. It low-pass filters before it decimates, so 48 kHz speech
or singing does not fold back into the band, and it uses a centred filter, so output
sample k sits at input position k * in_rate / 16000 with no added delay.
Output is linearly interpolated between filtered samples, which is accurate enough for
speech recognition, not for music analysis.
"""

from __future__ import annotations

import math

import numpy as np

TARGET_RATE = 16000
MIN_RATE = TARGET_RATE  # the filter cannot pass anything above the input's Nyquist
MAX_RATE = 192000
MAX_CHANNELS = 2
FILTER_HALF_TAPS = 32  # taps on each side of the centre, at the input rate
PASS_FRACTION = 0.45  # keep content below 0.45 * 16 kHz, leaving room above 8 kHz
# A block whose capture time is further than this from where the previous block ended
# starts a new time base, as PushPcmStream does for 16 kHz pushes.
GAP_TOLERANCE_MS = 2.0


class PushResampler:
    """Stateful conversion of interleaved S16LE PCM to 16 kHz mono S16LE."""

    def __init__(self, in_rate: int, channels: int):
        if not MIN_RATE <= in_rate <= MAX_RATE:
            raise ValueError(f"sample rate must be between {MIN_RATE} and {MAX_RATE} Hz")
        if not 1 <= channels <= MAX_CHANNELS:
            raise ValueError(f"channels must be between 1 and {MAX_CHANNELS}")
        self.in_rate = int(in_rate)
        self.channels = int(channels)
        self.ratio = self.in_rate / TARGET_RATE  # input samples per output sample
        self._taps = FILTER_HALF_TAPS
        self._kernel = self._make_kernel()
        self._reset(origin_ms=None)

    def _make_kernel(self) -> np.ndarray:
        size = 2 * self._taps + 1
        if self.in_rate == TARGET_RATE:
            kernel = np.zeros(size)
            kernel[self._taps] = 1.0  # nothing to remove: pass the samples through
            return kernel
        cutoff = PASS_FRACTION * TARGET_RATE / self.in_rate  # cycles per input sample
        n = np.arange(-self._taps, self._taps + 1, dtype=np.float64)
        kernel = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(size)
        return kernel / kernel.sum()

    def _reset(self, origin_ms: float | None) -> None:
        self._origin_ms = origin_ms  # capture time of input sample 0 of this time base
        self._in_total = 0  # input frames consumed in this time base
        self._raw = np.zeros(self._taps)  # mono input, starting at index _raw_base
        self._raw_base = -self._taps
        self._filt = np.zeros(0)  # filtered input, starting at index _filt_base
        self._filt_base = 0
        self._next_filtered = 0  # next input index whose filtered value is not computed yet
        self._next_out = 0  # next output sample index in this time base

    def process(self, pcm: bytes, capture_ms: float | None = None) -> tuple[bytes, float | None]:
        """Return (16 kHz mono PCM now ready, capture time of its first sample or None).

        The output can be empty, and it lags the input by at most the filter's half
        length, so the first call may return nothing.
        """
        frame = 2 * self.channels
        if len(pcm) % frame:
            raise ValueError("PCM byte length must be a whole number of frames")
        if capture_ms is not None and math.isfinite(capture_ms):
            if self._origin_ms is None or abs(capture_ms - self._expected_ms()) > GAP_TOLERANCE_MS:
                self._reset(origin_ms=float(capture_ms))
        else:
            capture_ms = None

        frames = np.frombuffer(pcm, dtype="<i2").astype(np.float64).reshape(-1, self.channels)
        mono = frames.mean(axis=1) / 32768.0
        self._in_total += len(mono)
        self._raw = np.concatenate([self._raw, mono])

        raw_end = self._raw_base + len(self._raw)
        count_to = raw_end - self._taps  # filtered values below this index are computable
        if count_to > self._next_filtered:
            window_start = self._next_filtered - self._taps - self._raw_base
            window_end = count_to + self._taps - self._raw_base
            filtered = np.convolve(self._raw[window_start:window_end], self._kernel, mode="valid")
            self._filt = np.concatenate([self._filt, filtered])
            self._next_filtered = count_to

        first_out = self._next_out
        end_out = math.ceil((self._next_filtered - 1) / self.ratio)  # exclusive
        out = b""
        out_capture = None
        if end_out > first_out:
            positions = np.arange(first_out, end_out, dtype=np.float64) * self.ratio
            known = np.arange(self._filt_base, self._filt_base + len(self._filt), dtype=np.float64)
            values = np.interp(positions, known, self._filt)
            out = np.clip(np.round(values * 32768.0), -32768, 32767).astype("<i2").tobytes()
            self._next_out = end_out
            if capture_ms is not None and self._origin_ms is not None:
                first_pos = first_out * self.ratio
                out_capture = self._origin_ms + first_pos * 1000.0 / self.in_rate

        self._trim()
        return out, out_capture

    def _expected_ms(self) -> float:
        return self._origin_ms + self._in_total * 1000.0 / self.in_rate

    def _trim(self) -> None:
        # Keep only what later outputs and filter windows still read.
        keep_filt = math.floor(self._next_out * self.ratio)
        drop = min(keep_filt - self._filt_base, len(self._filt))
        if drop > 0:
            self._filt = self._filt[drop:]
            self._filt_base += drop
        keep_raw = self._next_filtered - self._taps
        drop_raw = keep_raw - self._raw_base
        if drop_raw > 0:
            self._raw = self._raw[drop_raw:]
            self._raw_base += drop_raw
