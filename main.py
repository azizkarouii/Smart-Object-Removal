"""CLI. Exemples :
  python main.py --video data/videos/test.mp4 --out outputs/test
  python main.py --video 0 --show                         (caméra)
  python main.py --video v.mp4 --select-zone --save-config zone.json
"""
import argparse
import cv2
from object_removal.config import Settings, parse_zone
from object_removal.processor import process_video, stream
from object_removal.zone_picker import pick_zone

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True, help="chemin vidéo ou index de caméra (0)")
ap.add_argument("--out", help="dossier de sortie (vidéo annotée, events.csv, report.json)")
ap.add_argument("--config", help="fichier de paramètres JSON")
ap.add_argument("--zone", help="polygone normalisé 'x,y;x,y;...'")
ap.add_argument("--select-zone", action="store_true", help="dessiner la zone à la souris")
ap.add_argument("--save-config")
ap.add_argument("--show", action="store_true", help="afficher en direct")
ap.add_argument("--stride", type=int)
a = ap.parse_args()

s = Settings.load(a.config) if a.config else Settings()
src = int(a.video) if a.video.isdigit() else a.video
if a.zone: s.zone = parse_zone(a.zone)
if a.select_zone: s.zone = pick_zone(src) or s.zone
if a.stride: s.frame_stride = a.stride
if a.save_config: s.save(a.save_config)

def show(frame, t, events):
    for e in events: print(f"[{t:6.1f}s] {e['type']:10s} {e['item']} ({e['cls']}) personne={e['person']} {e['cause']}")
    if a.show:
        cv2.imshow("Smart Object Removal (q pour quitter)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"): raise KeyboardInterrupt

try:
    r = process_video(src, s, a.out, on_frame=show)
    print(f"\nTerminé : {r['n_removed']} retrait(s) détecté(s).")
except KeyboardInterrupt:
    pass
