"""Чтение RGB и расчёт нормализации по обучающей выборке."""

import numpy as np
from PIL import Image


def rgb(root, rel):
    """Загрузить снимок по относительному пути и привести его к трём каналам RGB."""
    with Image.open(root / rel) as image:
        return image.convert("RGB")


def normalization(root, train):
    """Вычислить среднее и СКО каналов по пикселям train после resize до 224×224.

    Пиксели приводятся к [0, 1], как в ToTensor. Использование только train
    исключает влияние validation/test на параметры нормализации.
    """
    sums = np.zeros(3)
    squares = np.zeros(3)
    pixels = 0
    for rel in train.filepath:
        image = rgb(root, rel).resize((224, 224), Image.Resampling.BILINEAR)
        x = np.asarray(image, dtype=np.float64).reshape(-1, 3) / 255
        sums += x.sum(axis=0)
        squares += (x * x).sum(axis=0)
        pixels += len(x)
    mean = sums / pixels
    # Var(X) = E[X²] − E[X]²; отсечение нулём убирает погрешность округления.
    std = np.sqrt(np.maximum(squares / pixels - mean**2, 0))
    # Для постоянного канала делитель 1 предотвращает деление на ноль.
    return mean.tolist(), np.where(std > 0, std, 1).tolist()
