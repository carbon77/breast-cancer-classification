# Обучение и оценка моделей

Основные эксперименты выполняются в [ноутбуке Google Colab для T4](../notebooks/02_train_colab.ipynb). Архитектуры моделей и порядок сравнения описаны в [плане экспериментов](../docs/baseline-experiment-plan.md).

## Локальная проверка в WSL

Команды используют изолированное окружение `.venv-training` с зависимостями CPU-обучения. При первом запуске uv установит их из lock-файла.

```sh
make train ARGS=--smoke
make evaluate ARGS=--smoke
```

Проверка создаёт 24 синтетических PNG, обучает Baseline CNN одну эпоху и оценивает сохранённый checkpoint. Split, checkpoint, отчёт и локальный MLflow находятся в `artifacts/training-smoke/`. Повторное обучение использует уже сохранённую эпоху. Результаты предназначены для проверки пайплайна.

Для эксперимента на локальном BUSI передавайте параметры Hydra через `ARGS`. Укажите один и тот же каталог результатов, модель и seed для обучения и оценки.

```sh
make train ARGS='model=baseline training.seed=42 dataset.root=data/busi paths.results_folder=artifacts/busi-experiments'
make evaluate ARGS='model=baseline training.seed=42 dataset.root=data/busi paths.results_folder=artifacts/busi-experiments'
```

Чтобы продолжить незавершённое обучение, добавьте `--resume` в начало `ARGS` для `make train`.
