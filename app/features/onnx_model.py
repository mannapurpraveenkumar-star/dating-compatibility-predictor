"""Load and run one pre-trained ONNX model with OpenCV (shared by every feature).

All our models are ONNX files: a standard format for trained neural networks.
OpenCV's ``cv2.dnn`` module runs them, so the app needs no PyTorch or TensorFlow.

A model is loaded the first time it is used ("lazy"), only one request uses it
at a time (a lock), and if its file is missing or broken the feature it serves
is reported as "not available" instead of crashing the analysis.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


class OnnxModel:
    def __init__(self, path: Path, name: str):
        self.path = Path(path)
        self.name = name
        self._net = None
        self._failed = False
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self.path.is_file() and not self._failed

    def release(self) -> None:
        """Free the loaded network (low-memory mode); it reloads on next use."""
        with self._lock:
            self._net = None

    def forward(self, blob: np.ndarray) -> np.ndarray | None:
        """Run the model on one prepared input; returns its outputs as a flat array."""
        if not self.available:
            return None
        with self._lock:
            try:
                if self._net is None:
                    self._net = cv2.dnn.readNetFromONNX(str(self.path))
                    log.info("%s model loaded", self.name)
                self._net.setInput(blob)
                return np.asarray(self._net.forward(), dtype=np.float64).ravel()
            except cv2.error:
                log.warning("%s model failed; feature disabled", self.name)
                self._failed = True
                return None


def softmax(x: np.ndarray) -> np.ndarray:
    """Turn raw model scores into probabilities that add up to 1."""
    e = np.exp(x - x.max())
    return e / e.sum()
