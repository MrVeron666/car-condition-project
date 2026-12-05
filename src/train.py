"""Обучение модели сегментации повреждений (YOLO11).

Пример:
    python -m src.train --epochs 50 --imgsz 416
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

from src.paths import RUNS_DIR, WEIGHTS_PATH, dataset_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение YOLO11-seg на датасете из data/")
    parser.add_argument("--model", default="yolo11n-seg.pt",
                        help="стартовые веса, по умолчанию предобученная YOLO11n-seg")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu", help="cpu, 0 (GPU) или mps")
    parser.add_argument("--patience", type=int, default=20,
                        help="остановиться, если метрика не растёт столько эпох")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)
    model.train(
        data=str(dataset_yaml()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        patience=args.patience,
        workers=2,
        seed=0,
        project=str(RUNS_DIR),
        name="train",
        exist_ok=True,
        plots=True,
    )

    best = Path(model.trainer.best)
    WEIGHTS_PATH.parent.mkdir(exist_ok=True)
    shutil.copy(best, WEIGHTS_PATH)
    print(f"Лучшие веса сохранены: {WEIGHTS_PATH}")


if __name__ == "__main__":
    main()
