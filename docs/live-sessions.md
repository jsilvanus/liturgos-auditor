# Live sessions (pull type)

The service pulls a live stream itself and publishes the text as Server-Sent Events. The client does not decode or chunk audio; it starts a session, listens, and stops it.

```
POST   /v1/live               {"source": "rtsp://mediamtx:8554/live/main", "language": "fi", "prompt": "...", "client_ref": "...", "delay_seconds": 0}  -> 202
GET    /v1/live               sessions
GET    /v1/live/{id}          status
GET    /v1/live/{id}/events   text/event-stream; Last-Event-ID resumes within the last 500 events
DELETE /v1/live/{id}          stop (cancels the fleet job)
```

All routes need the API key (when one is set). `source` must be `rtsp://`, `rtsps://` or `srt://` and its host must match `AUDITOR_STT_LIVE_SOURCE_HOSTS`; without that setting the feature is off (503). More than `AUDITOR_STT_MAX_LIVE_SESSIONS` active sessions answer 429.

## Optional PCM pre-roll

Existing `application/json` start requests remain unchanged. To submit buffered audio before the pulled stream, send `multipart/form-data` with a `metadata` field containing the usual start JSON and a binary `preroll` part:

```bash
curl -X POST http://localhost:8090/v1/live \\
  -F 'metadata={"source":"rtsp://mediamtx:8554/live/main","language":"fi","client_ref":"pivoice-main","has_preroll":true}' \\
  -F 'preroll=@preroll.pcm;type=application/octet-stream'
```

The pre-roll must be raw **16 kHz mono signed 16-bit little-endian PCM (S16LE)**, not a WAV file. Its duration is inferred from its byte length (32,000 bytes per second); there is no duration field. `has_preroll` defaults to false. If true, a non-empty binary part is required. If false, an unexpected non-empty pre-roll part is rejected. JSON requests may omit `has_preroll` or set it to false; true requires multipart because it needs the binary payload.

For safety, the pre-roll is limited to 10 MiB (about 5 minutes of PCM). The live source is opened and read immediately into a bounded FIFO (up to 32 seconds of PCM) while pre-roll is segmented. Auditor then feeds pre-roll through the same segmenter before draining the FIFO and continuing with live PCM, so audio is processed in order and only once. If the FIFO overflows, a `status` event with `state: "dropped"` and `reason: "live_buffer_overflow"` is emitted rather than silently hiding the loss. Because raw PCM has no capture timestamps, the service anchors the end of pre-roll near live-source startup; startup and transport latency can affect absolute wall-clock alignment.

## Delivery modes

By default, sessions publish events via Server-Sent Events on `GET /v1/live/{id}/events`.
Optionally, transcripts can also be pushed directly to a receiver (e.g. `pigateway`) via HTTP POST by including a `delivery` object in the start request:

```json
{
  "source": "rtsp://mediamtx:8554/live/main",
  "delivery": {
    "mode": "push",
    "url": "https://gateway.internal:3100/api/v1/transcripts",
    "token": "secret-token"
  }
}
```

- `mode`: `"sse"` (default, url/token omitted) or `"push"`.
- `url`: target receiver URL (`http://` or `https://`). The host must match an allowed pattern in `AUDITOR_STT_LIVE_PUSH_HOSTS` (comma-separated list, e.g. `gateway.internal,*.lan`). If push hosts are not configured, push mode is refused with 422.
- `token`: optional bearer token. When set, requests are sent with `Authorization: Bearer <token>`. The token is never exposed in status or logs.
- In push mode, transcripts are batched (up to 20 events) and sent as JSON:
  `{"session_id": "<id>", "events": [<transcript>]}`.
  Network errors and 5xx/429/401/403 responses are retried with exponential backoff.
- SSE events continue to be emitted even in push mode.

## Events

| event | data |
|---|---|
| `transcript` | `sequence`, `text`, `language`, `start`, `end` (seconds since the audio timeline begins; with pre-roll, from the start of the pre-roll), `wall_start`, `wall_end` (UTC, ISO 8601 with milliseconds), `delay_seconds` |
| `status` | `state`: `starting`, `running`, `reconnecting`, `clock_reset` (`drift_seconds`), `dropped` (a segment skipped because the model was busy or behind), `ended` (`reason`: `stopped`, `source_lost`, `error`, `shutdown`) |
| `error` | `message`, with URLs and credentials removed |

Only final transcripts are sent, one per speech segment (cut at pauses of 0.6 s, or in the longest gap once a segment reaches 10 s). Each carries its own absolute time, so a consumer never needs to know when the session started. The `sequence` keeps counting across reconnects.

## Noise filters

Whisper turns short noise blips and silence into a word or a stock phrase. Before a transcript is published, the session drops it when:

- the segment is shorter than `AUDITOR_STT_LIVE_MIN_SEGMENT_SECONDS` (default 0.8), reason `short`; it is dropped before the model runs;
- every segment of the result has `no_speech_prob` above `AUDITOR_STT_LIVE_NO_SPEECH_PROB` (0.6) and `avg_logprob` below `AUDITOR_STT_LIVE_MIN_AVG_LOGPROB` (-1.0), reason `no_speech`; if the model reports neither field the check is skipped;
- the whole text, ignoring case and punctuation, is one of `AUDITOR_STT_LIVE_DROP_PHRASES` (default `kiitos`, `kiitos katsomisesta`, `kiitos kun katsoit`, `tekstitys`, `thank you`, `thanks for watching`, `you`), reason `blocklist`. Longer captions containing those words are kept.

Each drop is a `status` event `{"state": "dropped", "reason": ..., "wall_start", "wall_end"}`, and the session counts them in `dropped: {short, no_speech, blocklist, busy, lag}` (in the session status). A dropped result is not carried into the prompt of the next segment. The thresholds are guesses: check them against a real service before relying on them.

## Delay

`delay_seconds` (request field; default `AUDITOR_STT_LIVE_DELAY_SECONDS`, `0`; at most `AUDITOR_STT_LIVE_MAX_DELAY_SECONDS`, `120`, else 422) holds each transcript back until `wall_end + delay_seconds`, so the text lines up with a stream that is itself delayed, for example a broadcast delay on the way to viewers. Only the moment of publishing moves: `start`, `end`, `wall_start` and `wall_end` stay the times of the source, and the event carries `delay_seconds` so a consumer can tell. Order and `sequence` are kept, and held text does not slow transcription of the next segments. A transcript already older than its release time is published at once. When the stream ends, the session stays open until the held text has been published; `DELETE` ends it immediately and drops what is still held. `status` events (`dropped`, `clock_reset`) are not delayed. The delay is measured against this host's clock, like the wall times.

## How it runs

1. With `AUDITOR_STT_STRIP=fleet` the service submits an fffleet **stream** job (`stdout: true`): `ffmpeg -rtsp_transport tcp -i <source> -vn -ac 1 -ar 16000 -f s16le pipe:1`, with `requires` from `AUDITOR_STT_LIVE_REQUIRES`. Use the generic `net:` capability so the job only lands on a worker that can reach the stream: start workers with `FFFLEET_PROBE=mediamtx=10.1.2.3:8554` and set `AUDITOR_STT_LIVE_REQUIRES=net:mediamtx`. The service reads the PCM from `GET /v1/jobs/{id}/stdout`. If the fleet is unreachable the same ffmpeg runs in this process, unless `AUDITOR_STT_FLEET_FALLBACK=off`. Without `AUDITOR_STT_STRIP=fleet` it always runs locally.
2. A reader thread cuts the PCM into segments (Silero VAD, loudness as fallback). Segments go through the inference queue at live priority, so they overtake batch chunks. While a session runs, `GET /status` reports `live.active` and queue estimates for batch jobs are marked as minimums. The previous text is passed as prompt.
3. When the stream ends or breaks, the session reconnects with backoff (1 s up to 10 s) for `AUDITOR_STT_LIVE_RECONNECT_SECONDS` without receiving data, then ends with `source_lost`. Every attempt is its own fleet job, `auditor-live-<session>-<attempt>`.

## Wall time

**Push sessions with capture times.** `POST /v1/live/{id}/audio` takes raw S16LE PCM as before. A sender that knows when its audio was captured adds the header `x-capture-ms` (epoch milliseconds, of the first sample in the body, from the sender's own clock). The Auditor then does not guess from arrival: each block's samples get the sender's time, a gap in the sender's audio starts a new time base (without smearing the bytes across it), and a sender clock reset moves the clock with `clock_reset`. A small mismatch (under 20 ms) does not move it. A body without the header is timed by arrival, as before. A non-numeric header gets 422. PiVoice sends this header when its `captureStamps` setting is on (the default); the Auditor ignores it when it is absent, so either side can be older.

**Other sample rates and channel counts.** A push body is 16 kHz mono S16LE unless the request says otherwise with `x-sample-rate` (16000 to 192000 Hz) and `x-channels` (1 or 2). Such a body is converted to 16 kHz mono before it reaches the models: the Auditor low-pass filters it, then takes every n-th sample with linear interpolation, and keeps the sender's `x-capture-ms` timeline, so the sample times stay aligned. The converter keeps state between requests, so block boundaries do not change the output. A capture time that does not follow on from the previous block starts a new time base, as for 16 kHz. Either header alone is enough; a missing one takes its default. Values outside those ranges, or a body that is not a whole number of frames, get 422. Senders that send neither header are unaffected.

The PCM has no clock. The first block read pins an anchor (wall time of its end); every later time is the anchor plus the sample position. While the reader has no backlog it compares the stream position with the wall clock, and when they differ by more than `AUDITOR_STT_LIVE_CLOCK_DRIFT_SECONDS` it moves the anchor and sends `clock_reset`. A backlog is old audio and does not move it. Times are as good as the host clocks (use NTP); the latency of the pipe from the worker is not subtracted, expect a fraction of a second to a few seconds of lateness.

## Not durable

Sessions live in memory. A restart ends them (the SSE connection closes); the client opens a new one. Ended sessions stay readable for five minutes. A stream job left on the fleet by a crash ends when its reader goes away.

## Not verified

Everything is tested against a fake fleet and synthetic audio. It has not run against a real MediaMTX, fleet or GPU.


## Adaptive radio delay control

Auditor exposes a per-live-session target delay for the radio relay. The policy starts at the minimum (0 seconds by default), increases the target when a measured caption-late mismatch is reported, and decreases it by a small step only after a sustained run of in-tolerance reports. The target is bounded by `AUDITOR_STT_LIVE_MAX_DELAY_SECONDS`. Early captions do not trigger a delay increase.

Report measured skew with `POST /v1/live/{id}/radio-delay/report`:

```json
{"mismatch_ms": 800, "tolerance_ms": 250}
```

Positive `mismatch_ms` means the caption arrived/presented too late relative to its audio. Negative values indicate early captions. The response contains `target_delay_seconds` and a `reason`. Use `PUT /v1/live/{id}/radio-delay` for a bounded explicit target, or `GET` to read the current target. Invalid/out-of-range explicit targets return 422. Updates are also emitted as SSE `status` events with `state: "radio_delay_target"`.

**Important boundary:** this is the Auditor-side control contract and policy only. The relay must read/apply the target to its own rolling audio buffer and keep its release position monotonic. Auditor does not buffer or output listener audio, and changing this target alone does not delay playback. The relay-side implementation is a separate change. The in-memory target is not durable across process restarts.

## Sound events (`sound`)

Off unless `AUDITOR_STT_SOUND=on` and a sound classifier is loaded (`LiveManager(sound_classifier=...)`; the classifier has `labels` and `scores(window)`, see `auditor_stt/sound.py`). The YAMNet adapter is `auditor_stt/sound_yamnet.py`; the model is loaded from `AUDITOR_STT_SOUND_MODEL_DIR`.

The sound lane (`serve/live/sound_lane.py`) classifies the whole incoming stream, in windows of 0.96 s, independently of the speech segmenter. Music, bells and applause with no speech are therefore labelled too. Push and pull sessions both use it. A worker thread runs the classifier; if it falls behind, the newest window is dropped (not waited for), so speech captions keep their timing. Audio before the session start (pre-roll) is not classified.

Each classifier window (0.96 s, `sound_window_seconds`) gets a tag set from the allow-listed AudioSet labels. A tag starts after 1.5 s continuously present and ends after 1.5 s absent, so captions do not flicker. Events:

```
event: sound
data: {"event": "start" | "end", "tag": "Taputusta", "label": "[Taputusta]", "at": "2026-12-06T12:00:01.000Z"}
```

Session end emits `end` for every active tag. Speech `transcript` events are unchanged. Clients that ignore unknown events keep working.
