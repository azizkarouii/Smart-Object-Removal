"""Évaluation quantitative des alertes de retrait.
CSV vérité terrain : video,removal_time_s  (une ligne par retrait ; removal_time_s vide = vidéo sans retrait)
Usage : python -m object_removal.evaluate data/ground_truth.csv [--tol 3] [--config cfg.json]"""
import argparse, csv
from collections import defaultdict
from pathlib import Path
from .config import Settings
from .detector import YoloTracker
from .processor import process_video


def match(pred, truth, tol):
    """Appariement glouton prédiction <-> vérité (|Δt| <= tol). Retourne (tp, fp, fn, délais)."""
    pred, used, delays = sorted(pred), set(), []
    for p in pred:
        c = [(abs(p - g), j) for j, g in enumerate(truth) if j not in used and abs(p - g) <= tol]
        if c:
            d, j = min(c); used.add(j); delays.append(p - truth[j])
    tp = len(used)
    return tp, len(pred) - tp, len(truth) - tp, delays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gt"); ap.add_argument("--tol", type=float, default=3.0); ap.add_argument("--config")
    a = ap.parse_args()
    s = Settings.load(a.config) if a.config else Settings()
    gt = defaultdict(list)
    for r in csv.DictReader(open(a.gt, encoding="utf-8")):
        gt[r["video"]]
        if r["removal_time_s"].strip():
            gt[r["video"]].append(float(r["removal_time_s"]))
    TP = FP = FN = 0; delays = []
    for v, truth in gt.items():
        rep = process_video(Path("data/videos") / v, s, tracker=YoloTracker(s))
        pred = [e["t_gone"] if e["t_gone"] is not None else e["t"] for e in rep["events"] if e["type"] == "REMOVED"]
        tp, fp, fn, d = match(pred, truth, a.tol)
        TP += tp; FP += fp; FN += fn; delays += d
        print(f"{v:30s} vrai={len(truth)} détecté={len(pred)}  TP={tp} FP={fp} FN={fn}")
    P = TP / (TP + FP) if TP + FP else 0.0; R = TP / (TP + FN) if TP + FN else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    print(f"\nPrécision={P:.2f}  Rappel={R:.2f}  F1={F:.2f}  | erreur temporelle moyenne = "
          f"{sum(abs(x) for x in delays)/max(len(delays),1):.2f}s (tolérance {a.tol}s)")


if __name__ == "__main__":
    main()
