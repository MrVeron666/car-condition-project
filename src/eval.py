"""Оценка модели на отложенной выборке.

Пример:
    python -m src.eval --split test
"""
import argparse
import json
from pathlib import Path

from src.detector import load_model
from src.paths import RUNS_DIR, WEIGHTS_PATH, dataset_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Метрики модели на valid или test")
    parser.add_argument("--weights", type=Path, default=WEIGHTS_PATH)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=416)
    args = parser.parse_args()

    model = load_model(args.weights)
    metrics = model.val(
        data=str(dataset_yaml()),
        split=args.split,
        imgsz=args.imgsz,
        device="cpu",
        project=str(RUNS_DIR),
        name=f"eval_{args.split}",
        exist_ok=True,
        verbose=False,
    )

    report = {
        "split": args.split,
        "box": {"mAP50": metrics.box.map50, "mAP50-95": metrics.box.map},
        "mask": {"mAP50": metrics.seg.map50, "mAP50-95": metrics.seg.map},
        "per_class_mask_mAP50": {
            model.names[int(c)]: float(metrics.seg.ap50[i])
            for i, c in enumerate(metrics.seg.ap_class_index)
        },
    }
    out = RUNS_DIR / f"metrics_{args.split}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Выборка: {args.split}")
    print(f"Рамки:  mAP50 = {report['box']['mAP50']:.3f}, mAP50-95 = {report['box']['mAP50-95']:.3f}")
    print(f"Маски:  mAP50 = {report['mask']['mAP50']:.3f}, mAP50-95 = {report['mask']['mAP50-95']:.3f}")
    for name, value in report["per_class_mask_mAP50"].items():
        print(f"  {name:8s} mAP50 (маски) = {value:.3f}")
    print(f"Отчёт: {out}")


if __name__ == "__main__":
    main()
