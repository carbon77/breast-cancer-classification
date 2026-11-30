# API инференса

## Запуск через Docker Compose

Подготовьте артефакт и запустите API из корня проекта.

```sh
make prepare-model
make up
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/model-info
curl --fail-with-body -F 'file=@scan.png' http://127.0.0.1:8000/api/v1/predict
make down
```

`make up` открывает API на `127.0.0.1:8000` после успешной загрузки модели. Стек API использует отдельный Compose-проект от MLflow. Если порт 8000 занят, задайте другой через `SERVING_PORT`, например `SERVING_PORT=18000 make up`.

## Запуск Uvicorn в WSL

Команды запускаются из корня проекта.

```bash
make prepare-model
uv run --locked uvicorn serving.app:app --no-access-log
```

Команда `make prepare-model` восстанавливает `exports/busi-batch.zip` через DVC и извлекает из него конфигурацию, манифест и ONNX в `artifacts/local-inference/serving/`. Для скачивания используйте [настройки доступа к DVC](../README.md#dvc). Архив содержит модель-кандидат, выбранную по validation.

Передайте PNG в поле `file` с помощью `curl`.

```bash
curl --fail-with-body -F 'file=@scan.png' http://127.0.0.1:8000/api/v1/predict
```

Ответ содержит `predicted_class`, `probabilities` и `model_version`. Сервис загружает модель один раз при запуске. Если артефакт отсутствует или не проходит проверку, запуск завершится с ошибкой.

## Проверка сервиса

`GET /health` отвечает после загрузки модели. `GET /model-info` выводит метаданные модели и классы. Для другого артефакта задайте `MODEL_CONFIG_PATH` перед запуском Uvicorn. Каждый HTTP-запрос добавляет JSON-запись с идентификатором, статусом и длительностью.

Локальная проверка с синтетической ONNX-моделью использует ту же команду, что и CI.

```sh
uv run --locked python -m tests.smoke_api
```

## Подготовка другого экспорта

В [02_train_colab.ipynb](../notebooks/02_train_colab.ipynb) выберите `mode=export`, `export_kind=inference` и источник. `selected` берёт итоговую модель из `report`. `run` берёт модель и seed завершённого запуска и помечает манифест как кандидат.

Распакуйте скачанный ZIP в `artifacts/local-inference/`. Из архива получится `serving/config.json` и папка `serving/models/<model_version>/` с ONNX и манифестом. Сохраните эту структуру путей.

Архив `busi-batch.zip` из [03_train_batch_colab.ipynb](../notebooks/03_train_batch_colab.ipynb) использует те же пути. Он содержит одного кандидата, выбранного по validation среди завершённых запусков.

Для локальной проверки артефакта можно напрямую вызвать `BusiPredictor`. Он проверяет манифест и SHA-256 файла ONNX и загружает модель в ONNX Runtime на CPU.

```python
from PIL import Image
from serving.inference import BusiPredictor

predictor = BusiPredictor("artifacts/local-inference/serving/config.json")
with Image.open("scan.png") as image:
    result = predictor.predict(image)
```

Маршруты и контракт HTTP описаны в [архитектуре](../docs/architecture.md). Предупреждение об исследовательском назначении и тепловые карты относятся к контракту приложения.
