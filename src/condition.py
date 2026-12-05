"""Вердикт о состоянии машины по найденным на фото объектам.

Модуль не зависит от PyTorch и Ultralytics, поэтому его легко тестировать.
"""
from collections import Counter
from dataclasses import dataclass

DAMAGE_LABELS = frozenset({"dent", "scratch"})
DIRT_LABELS = frozenset({"dirt"})

LABELS_RU = {
    "dent": "вмятина",
    "scratch": "царапина",
    "dirt": "грязь",
}


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 в пикселях


@dataclass(frozen=True)
class Condition:
    damaged: bool
    dirty: bool
    counts: dict[str, int]

    def summary(self) -> str:
        parts = []
        if self.damaged:
            found = [f"{LABELS_RU[label]}: {self.counts[label]}"
                     for label in sorted(DAMAGE_LABELS) if self.counts.get(label)]
            parts.append("найдены повреждения (" + ", ".join(found) + ")")
        if self.dirty:
            parts.append("машина грязная")
        if not parts:
            return "повреждений и грязи не найдено"
        return "; ".join(parts)


def assess(detections: list[Detection], min_confidence: float = 0.25) -> Condition:
    """Считает объекты по классам и решает, повреждена ли машина и грязная ли она.

    Детекции с уверенностью ниже `min_confidence` не учитываются.
    """
    kept = [d for d in detections if d.confidence >= min_confidence]
    counts = Counter(d.label for d in kept)
    return Condition(
        damaged=any(counts[label] for label in DAMAGE_LABELS),
        dirty=any(counts[label] for label in DIRT_LABELS),
        counts=dict(counts),
    )
