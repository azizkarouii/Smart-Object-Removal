"""Logique métier : surveillance d'objets dans une zone et détection de leur retrait.

Cycle de vie d'un objet : candidat -> surveillé -> (manquant) -> retiré [-> restitué]
Le monitor est indépendant du détecteur : il reçoit des détections trackées (Det) et des images.
"""
from collections import Counter, deque
from dataclasses import dataclass, field
import math
import cv2
import numpy as np
from .config import Settings


@dataclass
class Det:
    tid: int
    cls: str
    box: tuple          # x1, y1, x2, y2 en pixels
    conf: float = 1.0


@dataclass
class Item:
    id: str
    cls: str
    track_id: int
    box: tuple
    anchor: tuple                  # position d'enregistrement (centre)
    patch: np.ndarray              # vignette de référence (niveaux de gris)
    reg_t: float
    last_seen: float
    state: str = "monitored"       # monitored | missing | removed | returned
    near: deque = field(default_factory=deque)   # (t, person_id) personnes au contact
    moved_since: float = None
    removed_t: float = None        # instant de la confirmation
    gone_t: float = None           # dernier instant où l'objet était à sa place
    taker: int = None
    cause: str = ""
    traj: list = field(default_factory=list)     # (t, (cx, cy)) après retrait
    follow_tid: int = None
    exited: bool = False
    box_at_removal: tuple = None


def center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a, b):
    i = inter(a, b)
    u = area(a) + area(b) - i
    return i / u if u > 0 else 0.0


def expand(b, f):
    w, h = b[2] - b[0], b[3] - b[1]
    return (b[0] - w * f, b[1] - h * f, b[2] + w * f, b[3] + h * f)


def dist(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1])


def crop(gray, b):
    h, w = gray.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in b)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    return gray[y1:y2, x1:x2] if x2 - x1 >= 4 and y2 - y1 >= 4 else None


def patch_similarity(ref, cur):
    """Similarité 0..1 entre la vignette de référence et la zone actuelle (corrélation normalisée)."""
    if ref is None or cur is None:
        return 0.0
    cur = cv2.resize(cur, (ref.shape[1], ref.shape[0]))
    if ref.std() < 2 or cur.std() < 2:   # zone uniforme : corrélation indéfinie
        return 1.0 if abs(float(ref.mean()) - float(cur.mean())) < 10 else 0.0
    r = cv2.matchTemplate(cur, ref, cv2.TM_CCOEFF_NORMED)[0, 0]
    return float(max(0.0, r))


class ObjectRemovalMonitor:
    def __init__(self, settings: Settings):
        self.s = settings
        self.items: list = []
        self.persons: list = []
        self._cand = {}        # tid -> dict(cls, t0, anchor, last)
        self._n = 0
        self._poly_cache = None

    # ---------- utilitaires ----------
    def _poly(self, W, H):
        if self._poly_cache is None or self._poly_cache[0] != (W, H):
            self._poly_cache = ((W, H), np.array([(x * W, y * H) for x, y in self.s.zone], np.float32))
        return self._poly_cache[1]

    def in_zone(self, pt, W, H):
        return cv2.pointPolygonTest(self._poly(W, H), (float(pt[0]), float(pt[1])), False) >= 0

    def _match(self, it, objs, claimed):
        best, best_i = None, 0.3
        for d in objs:
            if id(d) in claimed or d.cls != it.cls:
                continue
            if d.tid == it.track_id:
                return d
            v = iou(d.box, it.box)
            if v > best_i:
                best, best_i = d, v
        return best

    def _event(self, typ, t, it, **kw):
        return dict(type=typ, t=round(t, 2), t_gone=round(it.gone_t, 2) if it.gone_t is not None else None,
                    item=it.id, cls=it.cls, person=it.taker, cause=it.cause, **kw)

    # ---------- mise à jour principale ----------
    def update(self, t, frame, dets):
        H, W = frame.shape[:2]
        diag = math.hypot(W, H)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        s = self.s
        persons = [d for d in dets if d.cls == s.person_class]
        objs = [d for d in dets if d.cls in s.watch_classes]
        self.persons = persons
        events, claimed = [], set()
        active = [it for it in self.items if it.state in ("monitored", "missing")]

        # 1) association des objets surveillés + contacts avec les personnes
        seen = set()
        for it in active:
            for p in persons:
                if inter(expand(p.box, s.person_expand), it.box) > 0:
                    it.near.append((t, p.tid))
            while it.near and t - it.near[0][0] > s.near_window:
                it.near.popleft()
            d = self._match(it, objs, claimed)
            if d is None:
                continue
            claimed.add(id(d)); seen.add(it.id)
            it.track_id, it.box, it.last_seen, it.state = d.tid, d.box, t, "monitored"
            # objet détecté mais emporté (il bouge loin de son emplacement d'origine)
            if dist(center(d.box), it.anchor) > s.move_frac * diag:
                it.moved_since = it.moved_since if it.moved_since is not None else t
                if t - it.moved_since >= s.move_secs:
                    self._remove(it, t, "déplacé", events, d)
            else:
                it.moved_since = None

        # 2) objets non vus : absence, occlusion, vérification de la vignette
        for it in active:
            if it.id in seen or it.state == "removed":
                continue
            it.state = "missing"
            gap = t - it.last_seen
            occluded = any(inter(p.box, it.box) > 0.3 * area(it.box) for p in persons)
            if gap >= s.missing_secs + (s.occlusion_grace if occluded else 0.0):
                if patch_similarity(it.patch, crop(gray, it.box)) >= s.patch_thr:
                    it.last_seen, it.state = t, "monitored"     # raté par le détecteur, objet encore là
                else:
                    self._remove(it, t, "disparu", events)

        # 3) suivi de l'objet retiré (trajectoire)
        for it in self.items:
            if it.state != "removed" or t - it.removed_t > s.follow_secs:
                continue
            ref = it.traj[-1][1] if it.traj else it.anchor
            radius = min(0.6, 0.12 + 0.08 * (t - it.gone_t)) * diag
            cands = [d for d in objs if id(d) not in claimed and d.cls == it.cls
                     and (d.tid == it.follow_tid or (dist(center(d.box), ref) <= radius
                                                     and dist(center(d.box), it.anchor) >= 0.1 * diag))]
            if cands:
                d = min(cands, key=lambda d: (d.tid != it.follow_tid, dist(center(d.box), ref)))
                claimed.add(id(d)); it.follow_tid = d.tid
                c = center(d.box)
            else:
                taker = next((p for p in persons if p.tid == it.taker), None)
                c = center(taker.box) if taker else None
            if c is not None:
                it.traj.append((t, c))
                if not it.exited and not self.in_zone(c, W, H):
                    it.exited = True
                    events.append(self._event("LEFT_ZONE", t, it))

        # 4) nouveaux objets : immobiles dans la zone assez longtemps
        live = set()
        for d in objs:
            if id(d) in claimed:
                continue
            live.add(d.tid)
            c = center(d.box)
            if not self.in_zone(c, W, H):
                self._cand.pop(d.tid, None)
                continue
            st = self._cand.get(d.tid)
            if st is None or dist(c, st["anchor"]) > s.stationary_frac * diag:
                st = self._cand[d.tid] = dict(t0=t, anchor=c)
            st["last"] = t
            if t - st["t0"] >= s.stable_secs:
                self._register(t, d, gray, diag, events)
                self._cand.pop(d.tid, None)
        for tid in [k for k, v in self._cand.items() if k not in live and t - v.get("last", t) > 2.0]:
            del self._cand[tid]
        return events

    def _register(self, t, d, gray, diag, events):
        c = center(d.box)
        for it in self.items:
            if it.state in ("monitored", "missing") and it.cls == d.cls and (
                    iou(it.box, d.box) > 0.3 or dist(it.anchor, c) < 0.03 * diag):
                return
        patch = crop(gray, d.box)
        if patch is None:
            return
        self._n += 1
        it = Item(id=f"objet_{self._n}", cls=d.cls, track_id=d.tid, box=d.box, anchor=c,
                  patch=patch.copy(), reg_t=t, last_seen=t)
        self.items.append(it)
        events.append(self._event("REGISTERED", t, it))
        for old in self.items:   # restitution : un objet réapparaît à la place d'un objet retiré
            if old.state == "removed" and old.cls == d.cls and dist(old.anchor, c) < 0.1 * diag:
                old.state = "returned"
                events.append(self._event("RETURNED", t, old))

    def _remove(self, it, t, cause, events, det=None):
        votes = Counter(pid for _, pid in it.near)
        it.taker = votes.most_common(1)[0][0] if votes else None
        it.state, it.cause, it.removed_t = "removed", cause, t
        it.gone_t = it.moved_since if (cause == "déplacé" and it.moved_since is not None) else it.last_seen
        it.box_at_removal = it.box
        if det is not None:
            it.follow_tid = det.tid
            it.traj.append((t, center(det.box)))
        events.append(self._event("REMOVED", t, it))
