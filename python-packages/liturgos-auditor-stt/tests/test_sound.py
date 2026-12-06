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


class _FakeClassifier:
    labels = ["Speech", "Applause"]

    def __init__(self, per_window):
        self.per_window = list(per_window)
        self.calls = 0

    def scores(self, window):
        self.calls += 1
        return [0.0, 0.9] if self.per_window[self.calls - 1] else [0.9, 0.0]


def test_classify_windows_emits_on_sustained_tag_and_skips_partial_window():
    import numpy as np
    from auditor_stt.sound import classify_windows

    # 10 Hz "sample rate", 10-sample windows: offsets land at t=0, 1, 2 s. Last 5 samples are a partial window.
    clf = _FakeClassifier([True, True, True])
    d = SoundDebouncer(hold_seconds=0.0, release_seconds=1.5)
    samples = np.zeros(35, dtype=np.float32)
    events = classify_windows(clf, d, samples, 100.0, window_samples=10, sample_rate=10)
    assert clf.calls == 3
    assert events == [{"type": "start", "tag": "Taputusta", "at": 100.0}]


def test_classify_windows_brief_tag_does_not_start():
    import numpy as np
    from auditor_stt.sound import classify_windows

    clf = _FakeClassifier([True, False, False])
    d = SoundDebouncer(hold_seconds=1.5)
    events = classify_windows(clf, d, np.zeros(30, dtype=np.float32), 0.0, window_samples=10, sample_rate=10)
    assert events == []
