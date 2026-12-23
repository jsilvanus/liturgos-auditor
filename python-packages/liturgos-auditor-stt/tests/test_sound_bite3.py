import csv

from auditor_stt.captions import Cue
from auditor_stt.sound import SoundDebouncer, classify_windows, events_to_cues, merge_cues
from auditor_stt.sound_yamnet import YamnetClassifier, load_labels


def test_load_labels_reads_display_names_in_order(tmp_path):
    path = tmp_path / "yamnet_class_map.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "mid", "display_name"])
        writer.writerow([0, "/m/09x0r", "Speech"])
        writer.writerow([1, "/m/07sqj", "Applause"])
    assert load_labels(path) == ["Speech", "Applause"]


def test_yamnet_adapter_averages_frames_with_fake_model():
    class Fake:
        def __call__(self, waveform):
            assert waveform.dtype.name == "float32"
            return ([[0.1, 0.9], [0.3, 0.7]], None, None)

    clf = YamnetClassifier(Fake(), ["Speech", "Applause"])
    scores = clf.scores([0.0, 0.1])
    assert clf.labels == ["Speech", "Applause"]
    assert abs(scores[0] - 0.2) < 1e-6 and abs(scores[1] - 0.8) < 1e-6


def test_events_to_cues_pairs_and_closes_open_tags():
    events = [
        {"type": "start", "tag": "Kellot", "at": 1.0},
        {"type": "end", "tag": "Kellot", "at": 4.0},
        {"type": "start", "tag": "Urut", "at": 5.0},
    ]
    cues = events_to_cues(events, end_at=9.0)
    assert cues == [Cue(1.0, 4.0, "[Kellot]"), Cue(5.0, 9.0, "[Urut]")]


def test_merge_cues_orders_by_start():
    speech = [Cue(2.0, 3.0, "Hei")]
    sound = [Cue(1.0, 1.5, "[Taputusta]")]
    assert [c.text for c in merge_cues(speech, sound)] == ["[Taputusta]", "Hei"]


def test_batch_pipeline_from_samples_to_cues():
    class Clf:
        labels = ["Church bell"]

        def scores(self, window):
            return [0.9]

    import numpy as np

    d = SoundDebouncer(hold_seconds=0.0, release_seconds=0.0)
    events = classify_windows(Clf(), d, np.zeros(30, dtype=np.float32), 0.0, window_samples=10, sample_rate=10)
    events += d.flush(3.0)
    assert events_to_cues(events, end_at=3.0) == [Cue(0.0, 3.0, "[Kellot]")]


def test_sound_cues_from_wav_blocks_do_not_lose_windows():
    import numpy as np
    from auditor_stt.sound import sound_cues_from_wav

    class FakeWav:
        sample_rate = 10
        num_samples = 50  # 5 windows of 10 samples at 10 Hz

        def read(self, start, end):
            return np.zeros(max(0, min(end, self.num_samples) - start), dtype=np.float32)

    class Clf:
        labels = ["Church bell"]
        calls = 0

        def scores(self, window):
            Clf.calls += 1
            return [0.9]

    cues = sound_cues_from_wav(Clf(), FakeWav(), window_samples=10, block_windows=2)
    assert Clf.calls == 5
    assert cues == [Cue(0.0, 5.0, "[Kellot]")]


def test_completed_job_serves_precomputed_sound_cues_without_wav(tmp_path):
    from fastapi.testclient import TestClient
    from auditor_stt.serve.app import create_app
    from auditor_stt.serve.jobs.store import JobStore

    store = JobStore(tmp_path / "jobs")
    job = store.create(source={"kind": "upload", "filename": "x.wav"}, params={"language": "fi", "chunk_seconds": 60.0, "word_timestamps": True})
    job_id = job["id"]
    store.update(job_id, audio={"duration_seconds": 5.0, "sample_rate": 16000}, chunks=[{"index": 0, "start": 0.0, "end": 5.0, "start_sample": 0, "end_sample": 80000}])
    store.write_chunk(job_id, 0, {"text": "Hei", "language": "fi", "segments": [{"start": 2.0, "end": 3.0, "text": "Hei", "words": [{"start": 2.0, "end": 3.0, "text": "Hei", "probability": 0.9}]}]})
    store.write_sound_cues(job_id, [Cue(0.5, 1.5, "[Kellot]")])
    store.set_status(job_id, "completed")
    store.remove_working_files(job_id)
    assert not store.audio_path(job_id).exists()

    app = create_app(job_store=store)

    class Clf:
        labels = ["Church bell"]
        def scores(self, window):
            return [0.9]

    app.state.sound_classifier = Clf()
    client = TestClient(app)
    resp = client.get(f"/v1/jobs/{job_id}/result?format=vtt&sound=1")
    assert resp.status_code == 200
    assert "[Kellot]" in resp.text
    assert "Hei" in resp.text
