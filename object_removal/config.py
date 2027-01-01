"""Paramètres de l'application (zone surveillée, classes, seuils temporels et spatiaux)."""
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

DEFAULT_WATCH = ["backpack", "handbag", "suitcase", "laptop", "cell phone", "bottle", "book",
                 "umbrella", "cup", "remote", "keyboard", "mouse", "scissors", "teddy bear"]


@dataclass
class Settings:
    # Zone surveillée : polygone en coordonnées normalisées (0..1), indépendant de la résolution
    zone: list = field(default_factory=lambda: [(0.2, 0.35), (0.8, 0.35), (0.8, 0.9), (0.2, 0.9)])
    watch_classes: list = field(default_factory=lambda: list(DEFAULT_WATCH))
    person_class: str = "person"
    # Détecteur / tracker
    weights: str = "yolo11n.pt"
    open_vocab: bool = False         # YOLO-World : détecter des classes hors COCO (ex. « broom ») décrites par leur nom
    world_weights: str = "yolov8s-worldv2.pt"
    conf: float = 0.25
    imgsz: int = 640
    frame_stride: int = 1            # traiter 1 image sur N (accélère sur CPU)
    # Logique métier (secondes de temps vidéo, fractions de la diagonale de l'image)
    stable_secs: float = 2.0         # immobile dans la zone pendant ce temps => objet surveillé
    stationary_frac: float = 0.02    # tolérance de mouvement pour "immobile"
    missing_secs: float = 1.5        # absence avant de suspecter un retrait
    occlusion_grace: float = 5.0     # délai supplémentaire si une personne masque l'objet
    patch_thr: float = 0.6           # similarité (0..1) au-delà de laquelle l'objet est jugé encore présent
    move_frac: float = 0.06          # déplacement qui signifie "l'objet est emporté"
    exit_secs: float = 1.5           # durée hors zone (objet déplacé) avant de conclure à un retrait
    follow_secs: float = 10.0        # durée du suivi de l'objet après le retrait
    near_window: float = 6.0         # fenêtre pour désigner la personne responsable
    cam_comp: bool = True            # compenser les mouvements de caméra (translation globale)
    cam_min_resp: float = 0.2        # confiance minimale de l'estimation du mouvement
    person_expand: float = 0.15      # marge autour d'une personne pour "contact" avec l'objet

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d["zone"] = [tuple(p) for p in d["zone"]]
        return cls(**d)


def parse_zone(text: str):
    """'0.2,0.3;0.8,0.3;0.8,0.9;0.2,0.9' -> [(x,y),...]"""
    pts = [tuple(float(v) for v in p.split(",")) for p in text.split(";") if p.strip()]
    if len(pts) < 3 or any(not (0 <= v <= 1) for p in pts for v in p):
        raise ValueError("Zone invalide : >= 3 points, coordonnées normalisées entre 0 et 1")
    return pts
