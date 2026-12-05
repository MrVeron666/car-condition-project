"""Проверка фото из командной строки.

Пример:
    python -m src.predict data/test/images --out runs/predict
"""
import argparse
from pathlib import Path

from PIL import Image

from src.condition import LABELS_RU, assess
from src.detector import detect, load_model
from src.paths import WEIGHTS_PATH

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_images(paths: list[Path]) -> list[Path]:
    images = []
    for path in paths:
        if path.is_dir():
            images.extend(sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES))
        else:
            images.append(path)
    return images


def main() -> None:
    parser = argparse.ArgumentParser(description="Поиск вмятин, царапин и грязи на фото машины")
    parser.add_argument("paths", nargs="+", type=Path, help="файлы или папки с фото")
    parser.add_argument("--weights", type=Path, default=WEIGHTS_PATH)
    parser.add_argument("--conf", type=float, default=0.25, help="порог уверенности")
    parser.add_argument("--out", type=Path, help="куда сохранить фото с разметкой")
    args = parser.parse_args()

    model = load_model(args.weights)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)

    for path in collect_images(args.paths):
        detections, annotated = detect(model, Image.open(path), conf=args.conf)
        condition = assess(detections, min_confidence=args.conf)
        print(f"{path.name}: {condition.summary()}")
        for d in detections:
            print(f"    {LABELS_RU.get(d.label, d.label)} {d.confidence:.2f}")
        if args.out:
            Image.fromarray(annotated).save(args.out / path.name)


if __name__ == "__main__":
    main()
