"""Воспроизводимое стратифицированное разбиение BUSI."""

import random

import pandas as pd

from busi_core import CLASSES


def stratify(frame):
    """Перемешать пути внутри каждого класса и разделить в пропорции 70/15/15."""
    rng = random.Random(42)
    rows = []
    for label in CLASSES:
        paths = sorted(frame.loc[frame["class"] == label, "filepath"])
        rng.shuffle(paths)
        train_end = round(0.70 * len(paths))
        validation_end = train_end + round(0.15 * len(paths))
        for name, subset in (
            ("train", paths[:train_end]),
            ("validation", paths[train_end:validation_end]),
            ("test", paths[validation_end:]),
        ):
            rows.extend((path, label, name) for path in subset)
    return pd.DataFrame(rows, columns=["filepath", "class", "split"])
