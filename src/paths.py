"""Общие пути проекта и подготовка конфигурации датасета."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
WEIGHTS_PATH = ROOT / "weights" / "car_damage_seg.pt"


def dataset_yaml() -> Path:
    """Пишет копию data/data.yaml с абсолютным путём к датасету.

    Ultralytics считает относительный `path` от своей папки datasets,
    поэтому путь к data/ подставляется явно, и проект работает из любой папки.
    """
    config = yaml.safe_load((DATA_DIR / "data.yaml").read_text(encoding="utf-8"))
    config["path"] = str(DATA_DIR)
    RUNS_DIR.mkdir(exist_ok=True)
    resolved = RUNS_DIR / "data.resolved.yaml"
    resolved.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return resolved
