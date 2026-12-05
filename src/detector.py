"""Загрузка модели и поиск повреждений на фото."""
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

from src.condition import Detection
from src.paths import WEIGHTS_PATH


def load_model(weights: Path = WEIGHTS_PATH) -> YOLO:
    if not Path(weights).exists():
        raise FileNotFoundError(
            f"Нет весов модели: {weights}. Обучите модель: python -m src.train"
        )
    return YOLO(str(weights))


def detect(model: YOLO, image: Image.Image, conf: float = 0.25,
           imgsz: int = 416) -> tuple[list[Detection], np.ndarray]:
    """Возвращает найденные объекты и фото с нарисованными масками (RGB)."""
    result = model.predict(image.convert("RGB"), conf=conf, imgsz=imgsz, verbose=False)[0]
    detections = [
        Detection(
            label=result.names[int(cls)],
            confidence=float(score),
            box=tuple(float(v) for v in xyxy),
        )
        for cls, score, xyxy in zip(result.boxes.cls, result.boxes.conf, result.boxes.xyxy)
    ]
    annotated = result.plot()[:, :, ::-1]  # BGR -> RGB
    return detections, annotated
