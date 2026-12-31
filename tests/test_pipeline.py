"""Test de bout en bout du pipeline vidéo avec un faux détecteur (pas de YOLO)."""
import json
import cv2
import numpy as np
from object_removal.config import Settings
from object_removal.monitor import Det
from object_removal.processor import process_video

W, H, FPS, N = 320, 240, 10, 90
TEX = np.random.default_rng(1).integers(0, 255, (30, 30), dtype=np.uint8)


def make_video(path):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(N):
        f = np.full((H, W, 3), 80, np.uint8)
        if i < 40:
            f[120:150, 150:180] = TEX[..., None]
        w.write(f)
    w.release()


class FakeTracker:
    def __init__(self): self.i = 0
    def __call__(self, frame):
        self.i += 1
        return [Det(1, "backpack", (150, 120, 180, 150))] if self.i <= 40 else []


def test_pipeline_complet(tmp_path):
    make_video(tmp_path / "v.mp4")
    s = Settings(); s.zone = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]
    rep = process_video(tmp_path / "v.mp4", s, tmp_path / "out", tracker=FakeTracker())
    assert rep["n_removed"] == 1
    assert (tmp_path / "out" / "annotated.mp4").exists() and (tmp_path / "out" / "events.csv").exists()
    assert json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))["n_removed"] == 1
    assert list((tmp_path / "out" / "snapshots").glob("removed_*.jpg"))
