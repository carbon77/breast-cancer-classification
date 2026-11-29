"""Точки входа для локального обучения и проверки пайплайна BUSI."""

import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
from PIL import Image

from busi import CLASSES
from busi.prepare import stratify
from scripts.run_experiment import SMOKE_RESULTS, run_experiment


def smoke_experiment(mode: str) -> None:
    root = SMOKE_RESULTS / "dataset"
    rng = np.random.default_rng(42)
    records = []
    for index, label in enumerate(CLASSES):
        folder = root / label
        folder.mkdir(parents=True, exist_ok=True)
        for sample in range(8):
            path = folder / f"{sample}.png"
            pixels = rng.integers(0, 64, (32, 32), dtype=np.uint8) + index * 64
            with Image.fromarray(pixels) as image:
                image.save(path)
            records.append((path.relative_to(root).as_posix(), label))

    frame = pd.DataFrame(records, columns=["filepath", "class"])
    split = stratify(frame).to_csv(index=False, lineterminator="\n")
    split_sha256 = hashlib.sha256(split.encode()).hexdigest()
    last = SMOKE_RESULTS / "runs/baseline/seed-42/last.pt"
    if mode == "new" and last.is_file():
        mode = "resume"
    os.environ.pop("MLFLOW_TRACKING_URI", None)
    run_experiment(
        [
            "model=baseline",
            "training.seed=42",
            "training.epochs=1",
            "training.pretrained=false",
            "dataset.name=synthetic-smoke",
            "dataset.image_size=32",
            f"dataset.root={json.dumps(str(root))}",
            f"paths.results_folder={json.dumps(str(SMOKE_RESULTS))}",
            "paths.storage=runtime",
            "run.device=cpu",
            f"run.mode={mode}",
        ],
        smoke_split_sha256=split_sha256,
    )


def main(mode: str) -> None:
    parser = argparse.ArgumentParser(
        description="Обучение и оценка моделей BUSI на CPU."
    )
    parser.add_argument("--smoke", action="store_true", help="Синтетический набор")
    if mode == "new":
        parser.add_argument("--resume", action="store_true", help="Продолжить обучение")
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    args = parser.parse_args()
    if args.smoke:
        if args.overrides or getattr(args, "resume", False):
            parser.error("--smoke использует фиксированные параметры")
        smoke_experiment(mode)
        return
    if getattr(args, "resume", False):
        mode = "resume"
    run_experiment(
        ["run.device=cpu", "paths.storage=runtime", *args.overrides, f"run.mode={mode}"]
    )
