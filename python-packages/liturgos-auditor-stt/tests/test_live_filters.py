"""Live transcript filters: short segments, silence-like results, whole-text phrase blocklist.

Synthetic inputs only: no recordings, no transcripts with names.
"""

from auditor_stt.serve.live.filters import DEFAULT_DROP_PHRASES, blocklisted, no_speech, normalise_phrase, too_short
from auditor_stt.serve.live.session import LiveConfig


def test_short_segments_are_dropped_below_the_minimum():
    assert too_short(100.0, 100.5, 0.8) is True
    assert too_short(0.0, 0.8, 0.8) is False  # exactly the minimum is kept
    assert too_short(100.0, 100.1, 0) is False  # 0 disables the check


def test_no_speech_needs_every_segment_to_look_silent():
    silent = {"no_speech_prob": 0.9, "avg_logprob": -1.4}
    speech = {"no_speech_prob": 0.05, "avg_logprob": -0.2}
    assert no_speech([silent, silent], 0.6, -1.0) is True
    assert no_speech([silent, speech], 0.6, -1.0) is False


def test_no_speech_is_skipped_when_the_fields_are_missing():
    assert no_speech([{"no_speech_prob": None, "avg_logprob": None}], 0.6, -1.0) is False
    assert no_speech([{"text": "x"}], 0.6, -1.0) is False
    assert no_speech([], 0.6, -1.0) is False


def test_blocklist_matches_the_whole_text_after_normalising():
    phrases = DEFAULT_DROP_PHRASES
    assert blocklisted("Kiitos.", phrases) is True
    assert blocklisted("  Kiitos katsomisesta!  ", phrases) is True
    assert blocklisted("Thank you", phrases) is True
    assert blocklisted("Kiitos teille kaikille", phrases) is False  # a longer caption is never dropped
    assert blocklisted("Herra olkoon teidän kanssanne", phrases) is False


def test_blocklist_does_not_match_a_word_inside_a_longer_text():
    assert blocklisted("you are welcome", DEFAULT_DROP_PHRASES) is False


def test_normalise_keeps_finnish_letters():
    assert normalise_phrase("Älä, pelkää!") == "äläpelkää"


def test_config_defaults_and_env_overrides():
    cfg = LiveConfig.from_env({})
    assert cfg.min_segment_seconds == 0.8
    assert cfg.no_speech_prob == 0.6
    assert cfg.min_avg_logprob == -1.0
    assert "kiitos" in cfg.drop_phrases

    env = {
        "AUDITOR_STT_LIVE_MIN_SEGMENT_SECONDS": "1.2",
        "AUDITOR_STT_LIVE_NO_SPEECH_PROB": "0.7",
        "AUDITOR_STT_LIVE_MIN_AVG_LOGPROB": "-0.8",
        "AUDITOR_STT_LIVE_DROP_PHRASES": "kiitos, thank you ,",
    }
    cfg = LiveConfig.from_env(env)
    assert (cfg.min_segment_seconds, cfg.no_speech_prob, cfg.min_avg_logprob) == (1.2, 0.7, -0.8)
    assert cfg.drop_phrases == ["kiitos", "thank you"]


def test_empty_drop_phrases_setting_turns_the_list_off():
    assert LiveConfig.from_env({"AUDITOR_STT_LIVE_DROP_PHRASES": ""}).drop_phrases == []
