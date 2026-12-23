"""PCM sources for live sessions: an fffleet stream job, or a local ffmpeg.

Both give 16 kHz mono signed 16-bit little-endian PCM through `read(n)` (bytes,
empty at the end) and `close()`. `close()` is safe to call from another thread.
"""

import logging
import queue
import shutil
import subprocess
import threading

import httpx

from ..jobs.fleet import FleetStripper, FleetUnavailableError, _error_text, _scrubber

logger = logging.getLogger(__name__)

LIVE_SCHEMES = ("rtsp", "rtsps", "srt")


def ffmpeg_args(url):
    """ffmpeg arguments after `-i <url>`'s own options; `url` is replaced by the caller's placeholder."""
    return ["-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"]


def _input_options(url):
    return ["-rtsp_transport", "tcp"] if url.lower().startswith(("rtsp:", "rtsps:")) else []


def stream_spec(fleet_id, url, requires=()):
    """The fleet job: ffmpeg pulls `url` and writes PCM to stdout, which this service reads from the fleet."""
    return {
        "contract": 1,
        "id": fleet_id,
        "kind": "stream",
        "stdout": True,
        "labels": {"app": "auditor-stt", "role": "live"},
        "requires": list(requires),
        "inputs": [{"name": "src", "uri": url}],
        "ffmpeg": {"args": [*_input_options(url), "-i", "{{input:src}}", *ffmpeg_args(url)]},
    }


class FleetPcmStream:
    """Stdout of a fleet stream job. Opening submits the job; closing cancels it."""

    def __init__(self, fleet: FleetStripper, fleet_id, url, *, requires=(), read_timeout=120.0):
        self.fleet = fleet
        self.fleet_id = fleet_id
        self._scrub = _scrubber(url)
        self._closed = threading.Event()
        self._response = None
        self._iter = None
        self._rest = b""
        self._submit(stream_spec(fleet_id, url, requires))
        self._read_timeout = read_timeout
        self._connect()

    def _submit(self, spec):
        response = self.fleet._request("POST", "/v1/jobs", json=spec)
        if response.status_code in (401, 403) or response.status_code >= 500:
            raise FleetUnavailableError(f"fleet answered {response.status_code}")
        if response.status_code == 422:
            raise OSError(self._scrub(_error_text(response)) or "the fleet rejected the live job")
        if response.status_code not in (200, 201, 202):
            raise FleetUnavailableError(f"fleet answered {response.status_code}")

    def _connect(self):
        # The orchestrator holds the request while the job is queued.
        client = self.fleet._client
        request = client.build_request(
            "GET",
            f"{self.fleet.config.url}/v1/jobs/{self.fleet_id}/stdout",
            headers=self.fleet._auth_headers(),
            timeout=httpx.Timeout(15.0, read=self._read_timeout),
        )
        try:
            self._response = client.send(request, stream=True)
        except httpx.HTTPError as exc:
            self.close()
            raise OSError(f"fleet stdout unreachable ({type(exc).__name__})") from None
        if self._response.status_code != 200:
            status = self._response.status_code
            self.close()
            raise OSError(f"fleet stdout answered {status}")
        self._iter = self._response.iter_raw(65536)

    def read(self, size):
        while len(self._rest) < size and not self._closed.is_set():
            try:
                self._rest += next(self._iter)
            except StopIteration:
                break
            except (httpx.HTTPError, OSError, ValueError):
                break
        data, self._rest = self._rest[:size], self._rest[size:]
        return data

    def close(self):
        if self._closed.is_set():
            return
        self._closed.set()
        try:
            if self._response is not None:
                self._response.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.fleet._request("DELETE", f"/v1/jobs/{self.fleet_id}")
        except FleetUnavailableError:
            logger.warning("Could not cancel fleet live job %s", self.fleet_id)


class LocalPcmStream:
    """ffmpeg run in this process; the fallback when no fleet is configured or reachable."""

    def __init__(self, url, *, ffmpeg="ffmpeg"):
        if shutil.which(ffmpeg) is None:
            raise OSError("ffmpeg is not installed")
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", *_input_options(url), "-i", url, *ffmpeg_args(url)]
        self._scrub = _scrubber(url)
        self._process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)

    def read(self, size):
        data = b""
        while len(data) < size:
            chunk = self._process.stdout.read(size - len(data))
            if not chunk:
                break
            data += chunk
        return data

    def close(self):
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
        try:
            self._process.stdout.close()
        except Exception:  # noqa: BLE001
            pass


class PushPcmStream:
    """In-memory 16 kHz mono S16LE PCM stream fed directly via HTTP push (no ffmpeg).

    A write may carry the sender's capture time (epoch ms of its first sample). `read`
    then reports, in `last_capture_ms`, the capture time of the first sample it returned,
    and never joins two pieces whose capture times do not follow on from each other, so
    a gap in the sender's audio shows up as a new capture time instead of being smeared
    over the bytes that follow it.
    """

    BYTES_PER_MS = 32  # 16 kHz, mono, S16LE
    CONTIGUOUS_TOLERANCE_MS = 2.0

    def __init__(self, max_chunks: int = 512):
        self._queue: queue.Queue[tuple[bytes, float | None] | None] = queue.Queue(maxsize=max_chunks)
        self._closed = threading.Event()
        self._eof = False
        self._pieces: list[list] = []  # [capture_ms | None, bytes], oldest first
        self._buffered = 0
        self.last_capture_ms: float | None = None

    def write(self, data: bytes, capture_ms: float | None = None) -> bool:
        if self._closed.is_set() or self._eof or not data:
            return False
        item = (data, capture_ms)
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            # Drop oldest chunk to stay bounded without blocking the HTTP handler.
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(item)
                return True
            except queue.Full:
                return False

    def finish(self) -> None:
        if self._eof:
            return
        self._eof = True
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass

    def read(self, size: int) -> bytes:
        while self._buffered < size and not self._closed.is_set():
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._buffered:
                    break
                continue
            if item is None:
                self._closed.set()
                break
            data, capture_ms = item
            self._pieces.append([capture_ms, data])
            self._buffered += len(data)
        out = bytearray()
        first_capture = None
        next_ms = None
        while self._pieces and len(out) < size:
            capture_ms, data = self._pieces[0]
            if out and capture_ms is not None and next_ms is not None:
                if abs(capture_ms - next_ms) > self.CONTIGUOUS_TOLERANCE_MS:
                    break  # a gap in the sender's audio: the next read starts there
            if not out:
                first_capture = capture_ms
            take = min(len(data), size - len(out))
            out += data[:take]
            self._buffered -= take
            if take == len(data):
                self._pieces.pop(0)
                next_ms = None if capture_ms is None else capture_ms + take / self.BYTES_PER_MS
            else:
                self._pieces[0] = [None if capture_ms is None else capture_ms + take / self.BYTES_PER_MS, data[take:]]
                next_ms = self._pieces[0][0]
        self.last_capture_ms = first_capture
        return bytes(out)

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        self.finish()
