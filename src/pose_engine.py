"""YOLOv8-pose inference wrapper.

Chosen over MediaPipe for robustness to partial occlusion and for CUDA
acceleration on the target RTX hardware. The engine returns per-frame COCO-17
keypoints and their confidences for the single most prominent person; downstream
modules own all smoothing, perspective, and rep logic.

Heavy dependencies (torch, ultralytics) are imported lazily so the pure-logic
modules and their tests stay importable without them.
"""

from __future__ import annotations

import numpy as np

NUM_KEYPOINTS = 17


def _resolve_device(requested: str | None) -> str:
    import torch

    if requested:
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


class PoseEngine:
    def __init__(self, model_path: str, min_confidence: float, device: str | None = None) -> None:
        from ultralytics import YOLO

        self.device = _resolve_device(device)
        self.min_confidence = min_confidence
        self._model = YOLO(model_path)

    def estimate(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (keypoints (17,2), confidences (17,)) for the main person.

        When no person is detected, keypoints are NaN and confidences are zero so
        the caller can treat it as a fully-occluded frame.
        """
        results = self._model.predict(frame, device=self.device, verbose=False)
        nan_kp = np.full((NUM_KEYPOINTS, 2), np.nan)
        zero_conf = np.zeros(NUM_KEYPOINTS)

        if not results:
            return nan_kp, zero_conf
        r = results[0]
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return nan_kp, zero_conf

        # Most prominent person = highest detection confidence.
        person = int(np.argmax(r.boxes.conf.cpu().numpy()))
        xy = r.keypoints.xy[person].cpu().numpy().astype(float)
        conf = r.keypoints.conf[person].cpu().numpy().astype(float)
        return xy, conf
