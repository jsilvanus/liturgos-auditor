from auditor_stt.sound import SoundDebouncer, bracket, tags_from_scores

LABELS = ["Speech", "Applause", "Music", "Bird", "Singing", "Pipe organ", "Silence"]


def test_bracket_form():
    assert bracket("Taputusta") == "[Taputusta]"


def test_only_allow_listed_labels_are_tagged():
    # Speech 0.9 and Bird 0.8 are not allow-listed; Applause 0.6 is.
    scores = [0.9, 0.6, 0.0, 0.8, 0.0, 0.0, 0.0]
    assert tags_from_scores(scores, LABELS) == {"Taputusta"}


def test_threshold_and_top_k():
    scores = [0.1, 0.5, 0.4, 0.0, 0.35, 0.3, 0.0]
    assert tags_from_scores(scores, LABELS) == {"Taputusta", "Musiikkia", "Laulua", "Urut"}
    assert tags_from_scores(scores, LABELS, min_score=0.45) == {"Taputusta"}
    assert tags_from_scores(scores, LABELS, top_k=1) == {"Taputusta"}


def test_length_mismatch_raises():
    try:
        tags_from_scores([0.5], LABELS)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_debouncer_starts_after_hold_and_ends_after_release():
    d = SoundDebouncer(hold_seconds=1.5, release_seconds=1.5)
    assert d.update(0.0, {"Kellot"}) == []
    assert d.update(1.0, {"Kellot"}) == []
    assert d.update(1.5, {"Kellot"}) == [{"type": "start", "tag": "Kellot", "at": 0.0}]
    assert d.update(2.0, set()) == []  # 0.5 s absent, below release
    assert d.update(3.0, set()) == [{"type": "end", "tag": "Kellot", "at": 1.5}]


def test_brief_blip_never_starts():
    d = SoundDebouncer(hold_seconds=1.5)
    assert d.update(0.0, {"Naurua"}) == []
    assert d.update(0.5, set()) == []
    assert d.update(1.0, {"Naurua"}) == []
    assert d.update(5.0, set()) == []


def test_flush_ends_active_tags_once():
    d = SoundDebouncer(hold_seconds=0.0)
    assert d.update(0.0, {"Urut"}) == [{"type": "start", "tag": "Urut", "at": 0.0}]
    assert d.flush(2.0) == [{"type": "end", "tag": "Urut", "at": 2.0}]
    assert d.flush(3.0) == []
