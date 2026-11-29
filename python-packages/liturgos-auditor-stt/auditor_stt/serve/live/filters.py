"""Filters for live transcripts that are noise rather than speech.

Whisper turns short noise blips and silence into a word or a stock phrase ("Kiitos", "Thank you").
These checks run before a transcript is published, each one with its own reason, so a dropped
segment is visible in a status event and in the session counters. Pure functions; no I/O.
"""

import re

# Typical filler outputs for silence or noise, in Finnish and English. Matched on the whole text only.
DEFAULT_DROP_PHRASES = (
    "kiitos",
    "kiitos katsomisesta",
    "kiitos kun katsoit",
    "tekstitys",
    "thank you",
    "thanks for watching",
    "you",
)

_NOT_WORD = re.compile(r"[\W_]+")


def normalise_phrase(text):
    """Lower case, with punctuation and whitespace removed: "Kiitos, katsomisesta!" -> "kiitoskatsomisesta"."""
    return _NOT_WORD.sub("", str(text).casefold())


def too_short(wall_start_s, wall_end_s, min_seconds):
    """True when the segment is shorter than min_seconds (wall times in epoch seconds)."""
    if min_seconds <= 0:
        return False
    return (wall_end_s - wall_start_s) < min_seconds


def no_speech(segments, no_speech_prob, min_avg_logprob):
    """True when every segment looks like silence to the model.

    Needs the per-segment `no_speech_prob` and `avg_logprob`. When a segment lacks them (an older host,
    or a model that does not report them) the check does not apply and the result is kept.
    """
    if not segments:
        return False
    for segment in segments:
        prob = segment.get("no_speech_prob")
        logprob = segment.get("avg_logprob")
        if prob is None or logprob is None:
            return False
        if not (prob > no_speech_prob and logprob < min_avg_logprob):
            return False
    return True


def blocklisted(text, phrases):
    """True when the whole text, normalised, equals one of the phrases (also normalised)."""
    normal = normalise_phrase(text)
    if not normal:
        return False
    return any(normal == normalise_phrase(phrase) for phrase in phrases if normalise_phrase(phrase))
