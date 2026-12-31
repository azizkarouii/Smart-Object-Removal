"""Sélection interactive de la zone : clic gauche = ajouter un point, clic droit = annuler,
Entrée = valider, Échap = annuler. Usage : python -m object_removal.zone_picker video.mp4 zone.json"""
import sys
import cv2
import numpy as np
from .config import Settings


def pick_zone(src):
    cap = cv2.VideoCapture(src); ok, img = cap.read(); cap.release()
    if not ok:
        raise IOError("Impossible de lire la première image")
    H, W = img.shape[:2]; pts = []

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN: pts.append((x, y))
        elif ev == cv2.EVENT_RBUTTONDOWN and pts: pts.pop()

    cv2.namedWindow("Zone"); cv2.setMouseCallback("Zone", cb)
    while True:
        v = img.copy()
        if len(pts) > 1: cv2.polylines(v, [np.array(pts, np.int32)], len(pts) > 2, (0, 255, 0), 2)
        for p in pts: cv2.circle(v, p, 4, (0, 0, 255), -1)
        cv2.putText(v, "clic: point | clic droit: annuler | Entree: valider | Echap: quitter", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow("Zone", v); k = cv2.waitKey(30) & 0xFF
        if k == 13 and len(pts) >= 3: break
        if k == 27: pts = []; break
    cv2.destroyAllWindows()
    return [(x / W, y / H) for x, y in pts] or None


if __name__ == "__main__":
    z = pick_zone(sys.argv[1])
    if z:
        s = Settings(); s.zone = z; s.save(sys.argv[2]); print("Zone enregistrée dans", sys.argv[2])
