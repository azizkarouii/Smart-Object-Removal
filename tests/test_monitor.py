"""Scénarios synthétiques (sans modèle YOLO) : 10 fps, image 640x480, zone par défaut."""
import numpy as np
from object_removal.config import Settings
from object_removal.monitor import Det, ObjectRemovalMonitor, patch_similarity

W, H, FPS = 640, 480, 10
ITEM = (300, 250, 360, 310)           # dans la zone (x 128..512, y 168..432)
rng = np.random.default_rng(0)
TEXTURE = rng.integers(0, 255, (60, 60), dtype=np.uint8)


def frame(item_present=True):
    f = np.full((H, W, 3), 90, np.uint8)
    if item_present:
        f[250:310, 300:360] = TEXTURE[..., None]
    return f


def run(script, s=None):
    """script : liste de (t_seconds, dets, item_present). Retourne (monitor, events)."""
    mon, evs = ObjectRemovalMonitor(s or Settings()), []
    for t, dets, present in script:
        evs += mon.update(t, frame(present), dets)
    return mon, evs


def seq(t0, t1, dets, present=True):
    return [(round(t / FPS, 2), dets, present) for t in range(int(t0 * FPS), int(t1 * FPS))]


def types(evs):
    return [e["type"] for e in evs]


def test_objet_enregistre_apres_immobilite():
    _, evs = run(seq(0, 3, [Det(1, "backpack", ITEM)]))
    assert types(evs) == ["REGISTERED"]


def test_objet_hors_zone_ignore():
    far = (10, 10, 60, 60)
    _, evs = run(seq(0, 4, [Det(1, "backpack", far)]))
    assert evs == []


def test_retrait_par_personne():
    person = Det(7, "person", (280, 150, 400, 440))
    script = seq(0, 3, [Det(1, "backpack", ITEM)]) \
        + seq(3, 4, [Det(1, "backpack", ITEM), person]) \
        + seq(4, 4.5, [person], present=False) \
        + seq(4.5, 9, [Det(7, "person", (500, 150, 620, 440))], present=False)  # la personne repart avec l'objet
    mon, evs = run(script)
    rem = [e for e in evs if e["type"] == "REMOVED"]
    assert len(rem) == 1 and rem[0]["person"] == 7
    assert 3.5 <= rem[0]["t_gone"] <= 4.0


def test_retrait_objet_emporte_toujours_detecte():
    person = Det(7, "person", (280, 150, 400, 440))
    script = seq(0, 3, [Det(1, "backpack", ITEM)])
    for k in range(40):                                 # l'objet glisse vers la droite hors de la zone
        x = 300 + k * 12
        script.append((3 + k / FPS, [Det(1, "backpack", (x, 250, x + 60, 310)), person], True))
    _, evs = run(script)
    assert "REMOVED" in types(evs) and "LEFT_ZONE" in types(evs)
    assert [e for e in evs if e["type"] == "REMOVED"][0]["cause"] == "déplacé"


def test_occlusion_courte_pas_de_fausse_alerte():
    person = Det(7, "person", (280, 150, 400, 440))
    script = seq(0, 3, [Det(1, "backpack", ITEM)]) \
        + seq(3, 5, [person], present=True)             # masqué 2 s, mais l'objet est toujours là physiquement
    script += seq(5, 8, [Det(1, "backpack", ITEM)])
    _, evs = run(script)
    assert "REMOVED" not in types(evs)


def test_detecteur_rate_mais_vignette_identique():
    script = seq(0, 3, [Det(1, "backpack", ITEM)]) + seq(3, 9, [], present=True)  # plus de détection, objet visible
    _, evs = run(script)
    assert "REMOVED" not in types(evs)


def test_restitution():
    script = seq(0, 3, [Det(1, "backpack", ITEM)]) + seq(3, 8, [], present=False) \
        + seq(8, 12, [Det(9, "backpack", ITEM)], present=True)
    _, evs = run(script)
    assert types(evs).count("REMOVED") == 1 and "RETURNED" in types(evs)


def test_similarite_vignette():
    a = frame(True)[250:310, 300:360, 0]; b = frame(False)[250:310, 300:360, 0]
    assert patch_similarity(a, a) > 0.99 and patch_similarity(a, b) < 0.3
