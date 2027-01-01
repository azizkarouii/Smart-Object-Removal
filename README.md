# Smart Object Removal

Projet semestriel n°4 – Sujet 4 (Object Tracking) – 5ᵉ année Génie Informatique (DS).
Système de surveillance qui **détecte le retrait d'un objet d'une zone définie, suit son déplacement et signale sa disparition**.

## Principe
1. **Détection + tracking** : YOLO11 (Ultralytics) + ByteTrack → identifiants persistants (personnes et objets).
2. **Enregistrement** : un objet d'une classe surveillée, **immobile dans la zone** pendant `stable_secs`, devient un objet surveillé (vignette de référence enregistrée).
3. **Retrait** détecté dans deux cas :
   - l'objet **disparaît** (absent `missing_secs`, délai prolongé si une personne le masque) et la vignette de référence (corrélation d'intensité **et** de contours, sur le cœur de la vignette) **ne correspond plus** à la scène → évite les fausses alertes quand le détecteur « rate » l'objet ;
   - l'objet est **encore détecté mais emporté** hors de la zone (plus de `exit_secs` secondes). Un objet simplement déplacé puis reposé dans la zone n'alerte pas (`RELOCATED`).
   - Les **mouvements de caméra** sont compensés (corrélation de phase + homographie ORB du fond).
4. **Responsable** : personne la plus souvent au contact de l'objet dans les `near_window` secondes précédentes.
5. **Suivi après retrait** : trajectoire de l'objet (ré-association par classe/distance, sinon trajectoire de la personne), événement `LEFT_ZONE` quand il sort de la zone.
6. **Restitution** : un objet réapparaissant à l'emplacement d'origine → `RETURNED`.

Événements : `REGISTERED`, `REMOVED`, `LEFT_ZONE`, `RETURNED`, `RELOCATED` (CSV + JSON + captures d'écran).

## Installation
```bash
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Les poids `yolo11n.pt` sont téléchargés automatiquement au premier lancement.

## Utilisation
```bash
# Interface graphique (vidéo ou caméra)
streamlit run app.py

# Ligne de commande
python main.py --video data/videos/test.mp4 --out outputs/test --show
python main.py --video data/videos/test.mp4 --select-zone --save-config zone.json   # dessiner la zone à la souris
python main.py --video 0 --show                                                      # caméra
python main.py --video v.mp4 --zone "0.2,0.3;0.8,0.3;0.8,0.9;0.2,0.9"
```

## Évaluation
Remplir `data/ground_truth.csv` (une ligne par retrait réel, `removal_time_s` vide pour une vidéo sans retrait), placer les vidéos dans `data/videos/` puis :
```bash
python -m object_removal.evaluate data/ground_truth.csv --tol 3
```
Métriques : précision, rappel, F1 des alertes et erreur temporelle moyenne.
Tests unitaires de la logique métier : `pytest -q`.

## Résultats (5 vidéos de réglage, zone par défaut)
Précision 1,00 · rappel 0,67 · F1 0,80 · erreur temporelle moyenne 0,43 s. Le retrait manqué est celui d'un balai (objet hors des classes COCO, non détecté). Aucune fausse alerte, y compris quand une personne masque l'objet. Ces vidéos ont servi au réglage : les résultats sur une vidéo inédite restent à mesurer.

## Structure
```
object_removal/  config.py  detector.py  monitor.py (logique métier)  processor.py  zone_picker.py  evaluate.py
app.py  main.py  tests/  data/  outputs/
```

## Données
Vidéos filmées par les étudiants (caméra fixe) ; scénarios, conditions et consentement des personnes filmées à documenter ici. Les vidéos ne sont pas versionnées.

## Limites connues
Objet entièrement masqué longtemps, objets hors des 80 classes COCO, changement d'éclairage brutal, caméra non fixe, plusieurs personnes très proches de l'objet (attribution du responsable ambiguë).
