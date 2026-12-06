"""YAMNet adapter for the sound classifier (sound captions, bite 3).

The model is NOT in this repository (CLAUDE.md: no model weights in the repo). Point
`from_model_dir` at a directory holding a TensorFlow SavedModel export of YAMNet and its
`yamnet_class_map.csv`. TensorFlow is imported only when a model is loaded, so the rest of
the service does not need it.
"""

import csv
from pathlib import Path

import numpy as np


def load_labels(class_map_path):
    """AudioSet display names in model output order, from YAMNet's yamnet_class_map.csv."""
    with open(class_map_path, newline="", encoding="utf-8") as handle:
        return [row["display_name"] for row in csv.DictReader(handle)]


class YamnetClassifier:
    """Adapts a loaded YAMNet model to the `labels` / `scores(window)` interface."""

    def __init__(self, model, labels):
        self._model = model
        self.labels = list(labels)

    def scores(self, window):
        """Mean class score over the frames of one window (float32 mono 16 kHz in [-1, 1])."""
        output = self._model(np.asarray(window, dtype=np.float32))
        frame_scores = np.asarray(output[0] if isinstance(output, (list, tuple)) else output)
        if frame_scores.ndim == 1:
            return frame_scores.tolist()
        return frame_scores.mean(axis=0).tolist()

    @classmethod
    def from_model_dir(cls, model_dir):
        import tensorflow as tf  # imported lazily: optional dependency

        model_dir = Path(model_dir)
        model = tf.saved_model.load(str(model_dir))
        return cls(model, load_labels(model_dir / "yamnet_class_map.csv"))
