# BUSI в Colab и Kaggle

Для EDA запускайте код из корня клона. Для подготовки нужны NumPy, pandas и Pillow, для EDA — matplotlib, для загрузчика — совместимая пара PyTorch и torchvision. В Python-ядре с PyTorch проверьте зависимости. При отсутствии пакетов установите их в то же ядро:

```python
%pip install numpy pandas pillow matplotlib torch torchvision
```

## Google Colab

Откройте [EDA-ноутбук](../notebooks/01_eda.ipynb) в Colab и добавьте ячейку перед первой ячейкой кода. Подключите Drive и создайте рабочую копию один раз:

```python
from google.colab import drive
from pathlib import Path
import subprocess

drive.mount("/content/drive")
project = Path("/content/drive/MyDrive/colab/breast-cancer-classification")
project.parent.mkdir(parents=True, exist_ok=True)
if not project.exists():
    subprocess.run(["git", "clone", "https://github.com/carbon77/breast-cancer-classification.git", str(project)], check=True)
root = Path("/content/drive/MyDrive/colab/data/busi")
art = project / "artifacts"
```

Скопируйте распакованный BUSI в `root` так, чтобы непосредственно в нём находились три каталога классов. Выполните общую ячейку подготовки ниже **до** исходных ячеек EDA: первая из них проверяет наличие split. Если выбрали другие пути, исправьте также `project` и `root` в первой исходной ячейке. Затем выполните ячейки EDA. Отчёты и графики в `artifacts/eda/` сохраняются в рабочей копии на Drive (CSV-отчёты лежат в самом `artifacts/`).

## Kaggle Notebooks

Подключите датасет [Breast Ultrasound Images Dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset) через Add Input. Включите интернет для клонирования репозитория. В ячейке ноутбука выполните:

```python
from pathlib import Path
import subprocess

project = Path("/kaggle/working/breast-cancer-classification")
if not project.exists():
    subprocess.run(["git", "clone", "https://github.com/carbon77/breast-cancer-classification.git", str(project)], check=True)
roots = [p.parent for p in Path("/kaggle/input").rglob("benign")
         if all((p.parent / name).is_dir() for name in ("normal", "benign", "malignant"))]
if len(roots) != 1:
    raise ValueError(f"Проверьте подключённый BUSI и выберите один корень: {roots}")
root = roots[0]
art = Path("/kaggle/working/artifacts")
```

## Подготовка и проверка одного батча

Выполните эту ячейку после настройки путей на выбранной платформе:

```python
import os
import sys

os.chdir(project)
subprocess.run([sys.executable, "-m", "busi.prepare", "--root", str(root),
                "--out", str(art)], check=True)

from busi.loading import loaders

batches, preprocessing = loaders(root, art / "splits/split_v2.csv")
images, labels = next(iter(batches["train"]))
assert images.shape[1:] == (3, 224, 224) and len(images) == len(labels)
print(images.shape, preprocessing["classes"], preprocessing["split_sha256"])
```

На Kaggle сохраните версию ноутбука с выполнением ячеек (Save Version → Save & Run All). После завершения проверьте `artifacts/splits/split_v2.csv` в Output сохранённой версии и скачайте нужные результаты. В Colab проверьте тот же файл на Drive.

## Обучение

Загрузите [ноутбук обучения](../notebooks/02_train_colab.ipynb) в Google Colab и выберите GPU T4, модель и seed. Достаточно файла `.ipynb`. Выберите `storage=drive`, чтобы продолжать обучение между сессиями, или `runtime` для временного диска. Ячейки устанавливают зависимости и получают BUSI версии 1 через KaggleHub. Для распакованной копии можно указать `dataset.root`.

Для проверки восстановления запустите одну эпоху, затем в новой сессии выберите `resume` и лимит 0. После завершения каждой пары модель × seed используйте `test` с теми же настройками. Когда готовы все девять результатов, запустите `report`. Таблицы и разбор ошибок будут в `reports/`. При прохождении порогов M1–M3 в `serving/` появится [версионированная модель](../serving/README.md). Правила сравнения описаны в [плане экспериментов](baseline-experiment-plan.md).

Для командной строки установите пакеты из ячейки установки ноутбука в окружение с совместимыми PyTorch и torchvision. Запускайте из корня репозитория:

```shell
python scripts/run_experiment.py model=resnet18 training.seed=43 run.mode=resume paths.results_folder=artifacts/busi-experiments
```

## Серия экспериментов за одну сессию

Загрузите [03_train_batch_colab.ipynb](../notebooks/03_train_batch_colab.ipynb) в Colab. В `EXPERIMENTS` уже есть по четыре запуска для Baseline CNN, ResNet‑18 и ViT Tiny с seed 42. Выберите `mode=run`, чтобы выполнить список. У каждого запуска свой `id`. Доступны пресеты `default`, `lower_lr`, `higher_decay` и `larger_batch`. Поля `lr`, `weight_decay` и `effective_batch` позволяют задать свои значения. Для сравнения гиперпараметров оставьте одинаковые модель, seed и лимит эпох.

Ноутбук последовательно обучает список на общем split и сохраняет checkpoints по эпохам. Для продолжения с Drive откройте ноутбук с тем же списком и папкой результатов. Завершённые запуски будут пропущены. Для изменённой конфигурации укажите новый `id`.

В конце скачивается `downloads/busi-batch.zip`. В нём есть `summary.csv` со статусами и validation-метриками, история для той же команды импорта MLflow и, при наличии завершённого запуска, ONNX лучшего кандидата. Режим `export` повторно собирает архив на CPU по сохранённым данным. Итоговый test проводится отдельно в одиночном ноутбуке.

### Локальный просмотр batch-экспериментов

После скачивания из Colab поместите `busi-batch.zip` в `exports/` в корне проекта. Чтобы версионировать экспорт, выполните:

```powershell
uv run --locked dvc add exports/busi-batch.zip
git add exports/busi-batch.zip.dvc exports/.gitignore
uv run --locked dvc push exports/busi-batch.zip.dvc
```

Коммит с `.dvc`-указателем позволяет восстановить ZIP из хранилища `storage`. Настройка доступа описана в [разделе DVC](../README.md#dvc).

```powershell
uv run --locked dvc pull exports/busi-batch.zip.dvc
```

Для хранения на одном компьютере добавьте `-r local` к обеим командам `dvc push` и `dvc pull`.

Скопируйте `.env.example` в `.env`, если файла ещё нет. Задайте `MLFLOW_POSTGRES_PASSWORD` до первого запуска PostgreSQL. Для строки подключения используйте пароль из букв и цифр. В PowerShell его можно сгенерировать командой `[guid]::NewGuid().ToString('N')`.

Запустите PostgreSQL и MLflow и импортируйте ZIP с компьютера:

```powershell
docker compose up -d --build --wait
uv run --with mlflow==3.10.1 python scripts/import_mlflow.py exports/busi-batch.zip --tracking-uri http://127.0.0.1:5000
```

В [локальном MLflow](http://127.0.0.1:5000) откройте эксперимент **BUSI ultrasound classification · batch**. В нём видны параметры, история метрик по эпохам и файлы каждого запуска. `summary.csv` и ONNX кандидата (если он был экспортирован) доступны внутри ZIP. Повторный импорт того же архива обновляет существующие запуски. После `docker compose down` база PostgreSQL и файлы артефактов сохраняются в томах Docker.

## История обучения в MLflow

По умолчанию MLflow хранит параметры, метрики и артефакты в папке результатов Colab. Для прямой отправки укажите URL сервера, доступного из Colab, через `tracking.uri` или переменную `MLFLOW_TRACKING_URI`. При возобновлении используйте тот же сервер.

Для переноса на ПК выберите `mode=export` и `export_kind=mlflow`. Параметр `mlflow_scope` выбирает текущую пару модель × seed (`run`) или все запуски с сохранёнными эпохами (`series`). ZIP загружается через браузер и сохраняется в `downloads/` в папке результатов.

Из корня проекта импортируйте скачанный ZIP и откройте интерфейс MLflow:

```shell
uv run --with mlflow==3.10.1 python scripts/import_mlflow.py "/path/to/busi-mlflow-series.zip"
uv run --with mlflow==3.10.1 mlflow ui --backend-store-uri sqlite:///artifacts/imported-mlflow/mlflow.db
```

Параметр `--tracking-uri` команды импорта выбирает существующий сервер. Повторный импорт дополняет тот же run и сохраняет номера эпох.

## ONNX для локального приложения

Выберите `mode=export` и `export_kind=inference`. `inference_source=selected` скачивает финальную модель из `report`, если та прошла M1–M3. `inference_source=run` скачивает лучший checkpoint завершённой пары модель × seed в формате ONNX с пометкой кандидата. Экспорт работает на CPU по сохранённым файлам. Распаковка и пример локального вызова описаны в [serving](../serving/README.md).
