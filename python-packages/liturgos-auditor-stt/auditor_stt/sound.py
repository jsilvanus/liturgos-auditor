"""Sound-event captions: turn classifier scores into Finnish tags, and debounce them.

Bite 1 of the sound-captions plan. Pure functions and a small state machine; no model
or I/O here. A classifier (YAMNet first) returns one score per AudioSet label for each
window; `tags_from_scores` keeps only the allow-listed labels, and `SoundDebouncer`
turns the per-window tags into start/end events so captions do not flicker.
"""

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set

# AudioSet display name -> Finnish caption tag (without brackets). Allow-list only:
# every other label is ignored. Singing is tagged as [Laulua] (decided by Juha 2026-12-06).
LABEL_TAGS: Dict[str, str] = {
    "Applause": "Taputusta",
    "Music": "Musiikkia",
    "Church bell": "Kellot",
    "Bell": "Kellot",
    "Pipe organ": "Urut",
    "Laughter": "Naurua",
    "Singing": "Laulua",
}

SAMPLE_RATE_HZ = 16000
WINDOW_SECONDS = 0.96  # YAMNet window

DEFAULT_MIN_SCORE = 0.30
DEFAULT_TOP_K = 10
DEFAULT_HOLD_SECONDS = 1.5
DEFAULT_RELEASE_SECONDS = 1.5


def bracket(tag: str) -> str:
    """Caption form of a tag: "Taputusta" -> "[Taputusta]"."""
    return f"[{tag}]"


def tags_from_scores(
    scores: Sequence[float],
    labels: Sequence[str],
    *,
    min_score: float = DEFAULT_MIN_SCORE,
    top_k: int = DEFAULT_TOP_K,
    tag_map: Optional[Dict[str, str]] = None,
) -> Set[str]:
    """Allow-listed tags for one window: labels among the top_k scores at or above min_score.

    `scores` and `labels` line up by index. Returns a set, so a tag counts once per window.
    """
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    mapping = LABEL_TAGS if tag_map is None else tag_map
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    tags: Set[str] = set()
    for index in ranked:
        if scores[index] < min_score:
            break
        tag = mapping.get(labels[index])
        if tag:
            tags.add(tag)
    return tags


@dataclass
class _TagState:
    candidate_since: Optional[float] = None
    last_seen: Optional[float] = None
    active: bool = False


@dataclass
class SoundDebouncer:
    """Per-tag start/end events from per-window tag sets.

    A tag starts once it has been seen continuously for `hold_seconds`, and ends once it
    has been absent for `release_seconds`. Times are the caller's clock (seconds).
    """

    hold_seconds: float = DEFAULT_HOLD_SECONDS
    release_seconds: float = DEFAULT_RELEASE_SECONDS
    _states: Dict[str, _TagState] = field(default_factory=dict)

    def update(self, now: float, tags: Iterable[str]) -> List[dict]:
        present = set(tags)
        events: List[dict] = []
        for tag in present:
            state = self._states.setdefault(tag, _TagState())
            state.last_seen = now
            if state.candidate_since is None:
                state.candidate_since = now
            if not state.active and now - state.candidate_since >= self.hold_seconds:
                state.active = True
                events.append({"type": "start", "tag": tag, "at": state.candidate_since})
        for tag, state in self._states.items():
            if tag in present:
                continue
            state.candidate_since = None
            if state.active and state.last_seen is not None and now - state.last_seen >= self.release_seconds:
                state.active = False
                events.append({"type": "end", "tag": tag, "at": state.last_seen})
        return events

    def flush(self, now: float) -> List[dict]:
        """End every active tag, e.g. when the session stops."""
        events = []
        for tag, state in self._states.items():
            if state.active:
                state.active = False
                state.candidate_since = None
                events.append({"type": "end", "tag": tag, "at": now})
        return events


def classify_windows(classifier, debouncer, samples, wall_start, *, window_samples, sample_rate=16000):
    """Run the classifier over whole windows of one segment and feed the debouncer.

    `samples` is float32 mono at `sample_rate`; `wall_start` is the segment start in seconds
    on the caller's clock. A trailing partial window is skipped. Returns the debouncer events.
    """
    if window_samples <= 0:
        raise ValueError("window_samples must be positive")
    events: List[dict] = []
    for offset in range(0, len(samples) - window_samples + 1, window_samples):
        window = samples[offset:offset + window_samples]
        scores = classifier.scores(window)
        tags = tags_from_scores(scores, classifier.labels)
        events.extend(debouncer.update(wall_start + offset / sample_rate, tags))
    return events


def events_to_cues(events, end_at):
    """Pair start/end events into caption cues like "[Taputusta]" with start and end times.

    A tag still active at the end of the list is closed at `end_at`. Returns cues sorted by start.
    """
    from .captions import Cue

    open_starts: Dict[str, float] = {}
    cues = []
    for event in events:
        tag = event["tag"]
        if event["type"] == "start":
            open_starts.setdefault(tag, event["at"])
        elif event["type"] == "end" and tag in open_starts:
            cues.append(Cue(open_starts.pop(tag), event["at"], bracket(tag)))
    for tag, start in open_starts.items():
        cues.append(Cue(start, max(end_at, start), bracket(tag)))
    return sorted(cues, key=lambda cue: (cue.start, cue.text))


def sound_cues_from_wav(classifier, wav, *, window_samples, block_windows=64):
    """Sound cues for a whole PCM16 WAV (a `Pcm16Wav`), read in blocks so memory stays bounded.

    Blocks are whole multiples of the window, so no window is split or skipped between blocks.
    """
    rate = wav.sample_rate
    total = wav.num_samples
    block = window_samples * block_windows
    debouncer = SoundDebouncer()
    events: List[dict] = []
    start = 0
    while start < total:
        samples = wav.read(start, start + block)
        events.extend(classify_windows(classifier, debouncer, samples, start / rate,
                                       window_samples=window_samples, sample_rate=rate))
        start += block
    duration = total / rate
    events.extend(debouncer.flush(duration))
    return events_to_cues(events, duration)


def merge_cues(speech_cues, sound_cues):
    """Speech and sound cues in time order (stable: speech first when starts tie)."""
    return sorted([*speech_cues, *sound_cues], key=lambda cue: cue.start)
