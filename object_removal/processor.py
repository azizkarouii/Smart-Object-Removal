"""Pipeline vidéo : lecture -> détection/tracking -> logique métier -> annotation -> rapport."""
import csv, json, subprocess, shutil, time
from pathlib import Path
import cv2
import numpy as np
from .config import Settings
from .monitor import ObjectRemovalMonitor, center

COL = dict(zone=(0, 200, 0), alert=(0, 0, 255), person=(255, 160, 0), ok=(0, 220, 255), miss=(0, 140, 255))
ALERT_SECS = 4.0


def draw(frame, mon: ObjectRemovalMonitor, t, alert_until, alert_text):
    H, W = frame.shape[:2]
    k = max(1.0, min(W, H) / 640)                      # textes et traits proportionnels à la résolution
    th, font = max(1, int(round(2 * k))), 0.5 * k
    poly = mon._poly(W, H).astype(np.int32)
    alerting = t < alert_until
    overlay = frame.copy()
    cv2.fillPoly(overlay, [poly], COL["alert"] if alerting else COL["zone"])
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
    cv2.polylines(frame, [poly], True, COL["alert"] if alerting else COL["zone"], th)
    for p in mon.persons:
        x1, y1, x2, y2 = map(int, p.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), COL["person"], th)
        cv2.putText(frame, f"personne #{p.tid}", (x1, max(int(20 * k), y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, font, COL["person"], th)
    n_mon = 0
    for it in mon.items:
        if it.state in ("monitored", "missing"):
            n_mon += 1
            x1, y1, x2, y2 = map(int, it.box)
            col = COL["ok"] if it.state == "monitored" else COL["miss"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, th)
            cv2.putText(frame, f"{it.id} {it.cls}" + (" ?" if it.state == "missing" else ""),
                        (x1, max(int(20 * k), y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, font, col, th)
        elif it.state == "removed":
            x1, y1, x2, y2 = map(int, it.box_at_removal)
            cv2.rectangle(frame, (x1, y1), (x2, y2), COL["alert"], max(1, th // 2))
            cv2.putText(frame, f"{it.id} RETIRE", (x1, max(int(20 * k), y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, font, COL["alert"], th)
            if len(it.traj) > 1:
                pts = np.array([c for _, c in it.traj], np.int32)
                cv2.polylines(frame, [pts], False, COL["alert"], th)
                cv2.circle(frame, tuple(int(v) for v in pts[-1]), int(5 * k), COL["alert"], -1)
    bar = int(34 * k)
    cv2.rectangle(frame, (0, 0), (W, bar), (30, 30, 30), -1)
    n_rem = sum(i.state == "removed" for i in mon.items)
    cv2.putText(frame, f"t={t:5.1f}s  surveilles: {n_mon}  retires: {n_rem}", (int(10 * k), int(23 * k)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6 * k, (255, 255, 255), th)
    if alerting:
        cv2.rectangle(frame, (0, H - int(44 * k)), (W, H), COL["alert"], -1)
        cv2.putText(frame, alert_text, (int(10 * k), H - int(14 * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.75 * k, (255, 255, 255), th)
    return frame


def alert_message(ev):
    who = f"par la personne #{ev['person']}" if ev["person"] is not None else "(personne non identifiee)"
    return f"ALERTE : {ev['item']} ({ev['cls']}) retire {who}"


def stream(src, settings: Settings, tracker=None):
    """Générateur : yield (frame_annotée, t, nouveaux_événements, monitor). `src` = chemin ou index caméra."""
    from .detector import YoloTracker
    tracker = tracker or YoloTracker(settings)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise IOError(f"Impossible d'ouvrir la source : {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    mon = ObjectRemovalMonitor(settings)
    alert_until, alert_text, n = -1.0, "", 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            if (n - 1) % settings.frame_stride:
                continue
            t = (n - 1) / fps
            events = mon.update(t, frame, tracker(frame))
            for ev in events:
                if ev["type"] == "REMOVED":
                    alert_until, alert_text = t + ALERT_SECS, alert_message(ev)
            yield draw(frame, mon, t, alert_until, alert_text), t, events, mon
    finally:
        cap.release()


def _h264(path):
    """Ré-encode en H.264 pour une lecture dans le navigateur (si ffmpeg disponible)."""
    try:
        import imageio_ffmpeg
        tmp = Path(str(path) + ".tmp.mp4")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(path),
                        "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(tmp)], check=True)
        shutil.move(str(tmp), str(path))
    except Exception:
        pass


def process_video(src, settings: Settings, out_dir=None, progress=None, tracker=None, on_frame=None):
    """Traite une vidéo complète. Écrit vidéo annotée, events.csv, report.json et snapshots dans out_dir."""
    out_dir = Path(out_dir) if out_dir else None
    writer, events_all, snaps = None, [], []
    total = 0
    if isinstance(src, (str, Path)):
        c = cv2.VideoCapture(str(src)); total = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); c.release()
    if out_dir:
        (out_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    i, t_start = 0, time.time()
    for frame, t, events, mon in stream(str(src) if isinstance(src, Path) else src, settings, tracker):
        i += 1
        if out_dir and writer is None:
            h, w = frame.shape[:2]
            fps = (cv2.VideoCapture(str(src)).get(cv2.CAP_PROP_FPS) or 30) / settings.frame_stride
            writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if writer:
            writer.write(frame)
        for ev in events:
            events_all.append(ev)
            if out_dir and ev["type"] in ("REMOVED", "RETURNED"):
                p = out_dir / "snapshots" / f"{ev['type'].lower()}_{ev['item']}_{ev['t']:.1f}s.jpg"
                cv2.imwrite(str(p), frame); snaps.append(str(p))
        if on_frame:
            on_frame(frame, t, events)
        if progress and total:
            progress(min(i * settings.frame_stride / total, 1.0))
    if writer:
        writer.release()
    removed = [e for e in events_all if e["type"] == "REMOVED"]
    report = dict(source=str(src), n_frames=i, seconds=round(time.time() - t_start, 1), n_events=len(events_all),
                  n_removed=len(removed), events=events_all,
                  settings=json.loads(json.dumps(settings.__dict__, default=list)))
    if out_dir:
        _h264(out_dir / "annotated.mp4")
        (out_dir / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
        with open(out_dir / "events.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["type", "t", "t_gone", "item", "cls", "person", "cause", "to"], extrasaction="ignore")
            w.writeheader(); w.writerows(events_all)
    return report
