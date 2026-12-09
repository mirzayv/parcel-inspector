"""Parcel inspection logic: run YOLO, then link each damage box to the parcel it sits on."""
from dataclasses import dataclass, field
from pathlib import Path
import os

import cv2
import numpy as np

DAMAGE_CLASSES = {"hole", "rip", "wet"}
# rip is the weakest class (test AP50 0.106), so it gets a lower bar than the rest
CLASS_CONF = {"package": 0.35, "hole": 0.30, "wet": 0.30, "rip": 0.20}
COLORS = {"package": (80, 200, 120), "hole": (60, 60, 230), "rip": (40, 140, 255), "wet": (230, 160, 40)}


@dataclass
class Box:
    label: str
    conf: float
    xyxy: tuple[float, float, float, float]

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def size(self) -> float:
        x1, y1, x2, y2 = self.xyxy
        return max(x2 - x1, y2 - y1)

    def gap(self, point: tuple[float, float]) -> float:
        """Distance from a point to the box edge; 0 when the point is inside."""
        x1, y1, x2, y2 = self.xyxy
        dx = max(x1 - point[0], 0, point[0] - x2)
        dy = max(y1 - point[1], 0, point[1] - y2)
        return (dx * dx + dy * dy) ** 0.5

    def contains(self, point: tuple[float, float]) -> bool:
        x1, y1, x2, y2 = self.xyxy
        return x1 <= point[0] <= x2 and y1 <= point[1] <= y2


@dataclass
class Parcel:
    box: Box
    damage: list[Box] = field(default_factory=list)

    @property
    def damaged(self) -> bool:
        return bool(self.damage)


class ParcelInspector:
    def __init__(self, weights: str | None = None, conf: float = 0.35, imgsz: int = 960):
        weights = weights or os.getenv("MODEL_PATH", str(Path(__file__).parent.parent / "weights" / "best.pt"))
        from ultralytics import YOLO  # imported here so the grouping logic can be tested without torch

        self.model = YOLO(weights)
        self.conf = conf
        # 960 instead of the 640 used in training: small holes on a webcam frame score higher
        self.imgsz = imgsz

    def detect(self, image: np.ndarray) -> list[Box]:
        floor = min([self.conf, *CLASS_CONF.values()])
        result = self.model.predict(image, conf=floor, imgsz=self.imgsz, verbose=False)[0]
        boxes = []
        for xyxy, cls, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
            label = result.names[int(cls)]
            if conf >= CLASS_CONF.get(label, self.conf):
                boxes.append(Box(label, float(conf), tuple(xyxy)))
        return boxes

    @staticmethod
    def group(boxes: list[Box], margin: float = 0.25) -> tuple[list[Parcel], list[Box]]:
        """Attach every damage box to the parcel whose box holds its center.
        The model sometimes draws a parcel box that stops short of the parcel's edge, so damage
        just outside a box goes to the nearest parcel when it is within `margin` of that box's size.
        Damage that is near no parcel is returned separately."""
        parcels = [Parcel(b) for b in boxes if b.label == "package"]
        loose = []
        for d in (b for b in boxes if b.label in DAMAGE_CLASSES):
            owner = next((p for p in parcels if p.box.contains(d.center)), None)
            if owner is None and parcels:
                near = min(parcels, key=lambda p: p.box.gap(d.center))
                if near.box.gap(d.center) <= margin * near.box.size:
                    owner = near
            (owner.damage if owner else loose).append(d)
        return parcels, loose

    def inspect(self, image: np.ndarray) -> dict:
        boxes = self.detect(image)
        parcels, loose = self.group(boxes)
        damaged = sum(p.damaged for p in parcels)
        # damage with no parcel box still counts as a finding (close-up photo of one box)
        status = "damaged" if damaged or loose else ("ok" if parcels else "no_parcel")
        return {
            "status": status,
            "parcels": len(parcels),
            "damaged_parcels": damaged + (1 if loose and not parcels else 0),
            "findings": sorted({d.label for p in parcels for d in p.damage} | {d.label for d in loose}),
            "boxes": [{"label": b.label, "conf": round(b.conf, 3), "xyxy": [round(v, 1) for v in b.xyxy]} for b in boxes],
        }

    @staticmethod
    def draw(image: np.ndarray, report: dict) -> np.ndarray:
        out = image.copy()
        for b in report["boxes"]:
            x1, y1, x2, y2 = map(int, b["xyxy"])
            color = COLORS.get(b["label"], (255, 255, 255))
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
            text = f'{b["label"]} {b["conf"]:.0%}'
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(out, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(out, text, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return out
