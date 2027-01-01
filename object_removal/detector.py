"""Détection + tracking ByteTrack (Ultralytics) -> liste de Det.
Par défaut YOLO11 (80 classes COCO). Avec `open_vocab`, YOLO-World détecte des classes décrites par leur nom."""
from .config import Settings
from .monitor import Det


class YoloTracker:
    def __init__(self, s: Settings):
        self.s = s
        if s.open_vocab:
            from ultralytics import YOLOWorld
            self.model = YOLOWorld(s.world_weights)
            self.model.set_classes(list(s.watch_classes) + [s.person_class])
            self.ids = None                       # toutes les classes définies ci-dessus
        else:
            from ultralytics import YOLO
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
