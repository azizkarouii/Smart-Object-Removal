"""Évaluation quantitative des alertes de retrait.
CSV vérité terrain : video,removal_time_s  (une ligne par retrait ; removal_time_s vide = vidéo sans retrait)
Usage : python -m object_removal.evaluate data/ground_truth.csv [--tol 3] [--config cfg.json] [--json out.json]"""
import argparse, csv, json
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


def read_gt(path):
    gt = defaultdict(list)
    for r in csv.DictReader(open(path, encoding="utf-8")):
        gt[r["video"]]
        if r["removal_time_s"].strip():
            gt[r["video"]].append(float(r["removal_time_s"]))
    return gt


def evaluate(gt_path, s: Settings, tol=3.0, video_dir="data/videos", verbose=True):
    TP = FP = FN = 0; delays = []; per = {}; frames = secs = 0
    for v, truth in read_gt(gt_path).items():
        rep = process_video(Path(video_dir) / v, s, tracker=YoloTracker(s))
        pred = [e["t_gone"] if e["t_gone"] is not None else e["t"] for e in rep["events"] if e["type"] == "REMOVED"]
        tp, fp, fn, d = match(pred, truth, tol)
        TP += tp; FP += fp; FN += fn; delays += d; frames += rep["n_frames"]; secs += rep["seconds"]
        per[v] = dict(truth=truth, pred=[round(p, 2) for p in pred], tp=tp, fp=fp, fn=fn)
        if verbose:
            print(f"{v:32s} vrai={truth} détecté={per[v]['pred']}  TP={tp} FP={fp} FN={fn}")
    P = TP / (TP + FP) if TP + FP else 0.0; R = TP / (TP + FN) if TP + FN else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return dict(precision=P, recall=R, f1=F, tp=TP, fp=FP, fn=FN, time_err=sum(abs(x) for x in delays) / max(len(delays), 1),
                fps=frames / secs if secs else 0.0, per_video=per)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gt"); ap.add_argument("--tol", type=float, default=3.0); ap.add_argument("--config")
    ap.add_argument("--json", help="écrire les résultats dans ce fichier")
    a = ap.parse_args()
    s = Settings.load(a.config) if a.config else Settings()
    r = evaluate(a.gt, s, a.tol)
    print(f"\nPrécision={r['precision']:.2f}  Rappel={r['recall']:.2f}  F1={r['f1']:.2f}  | erreur temporelle moyenne = "
          f"{r['time_err']:.2f}s (tolérance {a.tol}s) | {r['fps']:.1f} images/s")
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
