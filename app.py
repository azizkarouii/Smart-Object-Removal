"""Interface : .venv\\Scripts\\streamlit run app.py"""
import tempfile
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from object_removal.config import Settings, DEFAULT_WATCH, parse_zone
from object_removal.detector import YoloTracker
from object_removal.processor import stream, process_video

st.set_page_config(page_title="Smart Object Removal", layout="wide")
st.title("🛡️ Smart Object Removal")
st.caption("Surveillance : détecte le retrait d'un objet d'une zone définie, suit son déplacement et signale sa disparition.")

# ---------- barre latérale : configuration ----------
sb = st.sidebar
sb.header("Source")
mode = sb.radio("Entrée", ["Vidéo", "Caméra"])
up = sb.file_uploader("Vidéo", type=["mp4", "mov", "avi", "mkv"]) if mode == "Vidéo" else None
cam = sb.number_input("Index caméra", 0, 10, 0) if mode == "Caméra" else None

sb.header("Zone surveillée")
zmode = sb.radio("Définition", ["Rectangle", "Polygone (texte)"])
if zmode == "Rectangle":
    x1, x2 = sb.slider("x (gauche – droite)", 0.0, 1.0, (0.2, 0.8), 0.01)
    y1, y2 = sb.slider("y (haut – bas)", 0.0, 1.0, (0.35, 0.9), 0.01)
    zone = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
else:
    txt = sb.text_input("Points x,y;x,y;... (0..1)", "0.2,0.35;0.8,0.35;0.8,0.9;0.2,0.9")
    try:
        zone = parse_zone(txt)
    except ValueError as e:
        sb.error(str(e)); zone = Settings().zone

sb.header("Objets et seuils")
classes = sb.multiselect("Classes surveillées", DEFAULT_WATCH + ["bus", "chair", "tv", "apple", "banana"], DEFAULT_WATCH[:6])
stable = sb.slider("Immobile avant surveillance (s)", 0.5, 10.0, 2.0, 0.5)
missing = sb.slider("Absence avant alerte (s)", 0.5, 8.0, 1.5, 0.5)
stride = sb.slider("Traiter 1 image sur N (vitesse)", 1, 6, 2)
imgsz = sb.select_slider("Résolution du détecteur", [320, 480, 640, 960], 640)

s = Settings(zone=zone, watch_classes=classes, stable_secs=stable, missing_secs=missing,
             frame_stride=stride, imgsz=imgsz)

# ---------- prévisualisation de la zone ----------
src, first = None, None
if mode == "Vidéo" and up:
    tmp = Path(tempfile.mkdtemp()); src = tmp / up.name; src.write_bytes(up.getvalue())
    cap = cv2.VideoCapture(str(src)); ok, first = cap.read(); cap.release()
elif mode == "Caméra":
    src = int(cam)

if first is not None:
    H, W = first.shape[:2]
    prev = first.copy()
    cv2.polylines(prev, [np.array([(x * W, y * H) for x, y in zone], np.int32)], True, (0, 255, 0), 3)
    st.image(cv2.cvtColor(prev, cv2.COLOR_BGR2RGB), caption="Aperçu de la zone (modifie-la dans la barre latérale)", width=300)
elif src is None:
    st.info("Charge une vidéo ou choisis la caméra pour commencer.")

# ---------- exécution ----------
if src is not None and st.button("▶ Lancer la surveillance", type="primary"):
    with st.spinner("Chargement du modèle…"):
        tracker = YoloTracker(s)
    left, right = st.columns([1, 1])
    view, log = left.empty(), right.empty()
    alert = st.empty(); bar = st.progress(0.0)
    rows = []
    if mode == "Vidéo":
        out = tmp / "out"
        total = int(cv2.VideoCapture(str(src)).get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        k = {"i": 0}
        def on_frame(frame, t, events):
            k["i"] += 1
            if k["i"] % 2 == 0:
                view.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width=320)
            for e in events:
                rows.append(e)
                if e["type"] == "REMOVED":
                    alert.error(f"🚨 {e['item']} ({e['cls']}) retiré à t={e['t_gone']}s — personne #{e['person']}")
            log.dataframe(pd.DataFrame(rows)[["type", "t", "item", "cls", "person"]] if rows else pd.DataFrame())
            bar.progress(min(k["i"] * s.frame_stride / total, 1.0))
        rep = process_video(src, s, out, tracker=tracker, on_frame=on_frame)
        bar.progress(1.0)
        st.success(f"Terminé : {rep['n_removed']} retrait(s) détecté(s).")
        vcol, _ = st.columns([1, 2])
        vcol.video((out / "annotated.mp4").read_bytes())
        c1, c2 = st.columns(2)
        c1.download_button("Télécharger la vidéo annotée", (out / "annotated.mp4").read_bytes(), "annotated.mp4")
        c2.download_button("Télécharger les événements (CSV)", (out / "events.csv").read_bytes(), "events.csv")
        snaps = sorted((out / "snapshots").glob("*.jpg"))
        if snaps:
            st.subheader("Captures des événements")
            st.image([str(p) for p in snaps], caption=[p.stem for p in snaps], width=240)
    else:
        stop = st.checkbox("Arrêter")
        for frame, t, events, mon in stream(src, s, tracker):
            view.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width=320)
            for e in events:
                rows.append(e)
                if e["type"] == "REMOVED":
                    alert.error(f"🚨 {e['item']} ({e['cls']}) retiré — personne #{e['person']}")
            if rows:
                log.dataframe(pd.DataFrame(rows)[["type", "t", "item", "cls", "person"]])
