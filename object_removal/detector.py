"""Détection YOLO + tracking ByteTrack (Ultralytics) -> liste de Det."""
from .config import Settings
from .monitor import Det


class YoloTracker:
    def __init__(self, s: Settings):
        from ultralytics import YOLO
        self.s = s
        self.model = YOLO(s.weights)
        wanted = set(s.watch_classes) | {s.person_class}
        self.ids = [i for i, n in self.model.names.items() if n in wanted]

    def __call__(self, frame):
        r = self.model.track(frame, persist=True, tracker="bytetrack.yaml", classes=self.ids,
                             conf=self.s.conf, imgsz=self.s.imgsz, verbose=False)[0]
        b = r.boxes
        if b is None or b.id is None:
            return []
        names = self.model.names
        return [Det(int(i), names[int(c)], tuple(map(float, xy)), float(cf))
                for i, c, xy, cf in zip(b.id.tolist(), b.cls.tolist(), b.xyxy.tolist(), b.conf.tolist())]
