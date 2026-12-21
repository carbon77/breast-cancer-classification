# API инференса

## Запуск через Docker Compose

Подготовьте артефакт и запустите API Spring Boot и Streamlit из корня проекта.

```sh
make prepare-model
make up
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/model-info
curl --fail-with-body -F 'file=@scan.png' http://127.0.0.1:8000/api/v1/predict
make down
```

`make up` открывает API на `127.0.0.1:8000` после успешной загрузки модели и запускает [интерфейс Streamlit](../frontend/README.md) на `127.0.0.1:8501`. Стек сервинга использует отдельный Compose-проект от MLflow. Если порт 8000 занят, задайте другой через `SERVING_PORT`, например `SERVING_PORT=18000 make up`.

## Локальный запуск API

Установите JDK 25. Команды запускаются из корня репозитория. В Windows используйте `.\serving\gradlew.bat -p serving` вместо `sh serving/gradlew -p serving`.

```bash
make prepare-model
sh serving/gradlew -p serving bootRun
```

Команда `make prepare-model` восстанавливает `exports/busi-batch.zip` через DVC и готовит конфигурацию, манифест и графы ONNX в `artifacts/local-inference/serving/`. Для скачивания используйте [настройки доступа к DVC](../README.md#dvc). Архив содержит модель-кандидат, выбранную по validation. Если модель уже была установлена до перехода на Java, повторите подготовку для нужной версии, чтобы сгенерировать граф тепловой карты из имеющегося ZIP.

Передайте PNG в поле `file` с помощью `curl`.

```bash
curl --fail-with-body -F 'file=@scan.png' http://127.0.0.1:8000/api/v1/predict
```

Ответ содержит `predicted_class`, `probabilities` и `model_version`. Сервис загружает модель один раз при запуске. Если артефакт отсутствует или не проходит проверку, запуск завершится с ошибкой.

Чтобы получить тепловую карту, добавьте `include_heatmap=true`.

```bash
curl --fail-with-body -F 'file=@scan.png' 'http://127.0.0.1:8000/api/v1/predict?include_heatmap=true'
```

В ответ добавится объект `heatmap`. Поле `method` содержит `grad-cam` для Baseline CNN и ResNet‑18 или `attention-rollout` для ViT Tiny. При `available: true` поле `image_base64` содержит PNG-наложение на снимок с пропорциональным масштабированием до 1024 пикселей по длинной стороне, а поле `format` равно `png`. Если карта недоступна, ответ содержит предсказание и `"heatmap": {"available": false}`.

Откройте [Swagger UI](http://127.0.0.1:8000/docs) и используйте **Try it out** у `POST /api/v1/predict`, чтобы отправить PNG. Схема доступна по адресу [OpenAPI](http://127.0.0.1:8000/openapi.json). При изменении `SERVING_PORT` подставьте выбранный порт в ссылки.

Формат проверяется по содержимому. Лимиты составляют 10 МиБ на файл, 11 МиБ на multipart-запрос и 16 мегапикселей на изображение.

| Код | Причина |
| --- | --- |
| `400` | Файл пуст, повреждён или форма некорректна. |
| `413` | Превышен лимит файла, запроса или числа пикселей. |
| `415` | Распознан формат изображения, отличный от PNG. |
| `422` | Поле `file` отсутствует или передано без файла. |

## Проверка сервиса

`GET /health` отвечает после загрузки модели и пробного предсказания. `GET /model-info` выводит метаданные загруженной версии, классы и признак `heatmap_available`. `GET /metrics` отдаёт метрики в формате Prometheus. В запросе можно передать UUID через `X-Request-ID`. API возвращает этот идентификатор или создаёт свой и добавляет его в JSON-лог вместе с маршрутом, статусом и длительностью.

[Запуск и проверка стека мониторинга](../docs/observability-plan.md#как-проверить)

Локальная проверка с синтетической ONNX-моделью использует ту же команду, что и CI.

```sh
sh serving/gradlew -p serving check bootJar
uv run --directory frontend --locked --group frontend python -m tests.smoke_api
```

## Настройки и смена модели

| Переменная | Назначение |
| --- | --- |
| `MODEL_CONFIG_PATH` | Путь к конфигурации сервинга. По умолчанию используется `artifacts/local-inference/serving/config.json`. |
| `MODEL_PATH` | Путь к ONNX. По умолчанию используется файл из манифеста. SHA‑256 проверяется в обоих случаях. |
| `MODEL_VERSION` | Ожидаемая версия при запуске. При несовпадении с манифестом сервис завершает запуск с ошибкой. |

В Compose пути указываются внутри контейнера. Каталог `artifacts/local-inference/serving/` с хоста доступен по пути `/app/artifacts/local-inference/serving/`.

### Версии из ноутбука 03

Скачайте ZIP нужной модели из [03_train_batch_colab.ipynb](../notebooks/03_train_batch_colab.ipynb) и поместите его в `exports/`. Используйте имя файла без `.zip` как `MODEL_RELEASE`. Подставьте имя скачанной версии вместо `VERSION` в командах ниже.

```sh
make add-model MODEL_RELEASE=VERSION
make push-model MODEL_RELEASE=VERSION
git add exports/VERSION.zip.dvc exports/.gitignore
```

Закоммитьте DVC-указатель и `.gitignore`, чтобы восстановить версию из другого клона. По умолчанию используется `storage`. Для локального хранилища передайте `DVC_REMOTE=local` при публикации и восстановлении. [Настройка доступа к DVC](../README.md#dvc)

```sh
make pull-model MODEL_RELEASE=VERSION
make prepare-model MODEL_RELEASE=VERSION
make switch-model MODEL_RELEASE=VERSION
```

`pull-model` скачивает ZIP, `prepare-model` скачивает и устанавливает модель, а `switch-model` выполняет всю процедуру и пересоздаёт API и Streamlit в проекте `busi-serving`. Для этих контейнеров `switch-model` использует стандартный путь к конфигурации, ONNX из её манифеста и запрошенную версию. Команда ждёт готовности обоих сервисов. Ошибка скачивания или проверки архива останавливает команду до пересоздания контейнеров. Для отката передайте предыдущую версию в `switch-model`. Сверьте `model_version` в `/model-info` и в результате классификации.

### Ручная установка ZIP

В [02_train_colab.ipynb](../notebooks/02_train_colab.ipynb) выберите `mode=export`, `export_kind=inference` и источник. `selected` берёт итоговую модель из `report`. `run` берёт модель и seed завершённого запуска и помечает манифест как кандидат.

Сохраните ZIP действующей версии для отката. Подготовьте новый экспорт на хосте, пока текущий API обслуживает запросы.

```bash
uv run --project frontend --locked python -m model_prep.prepare_model /path/to/new-export.zip
```

Для нестандартного пути конфигурации передайте `--config-path`. Команда проверяет манифест, SHA‑256 и пробное предсказание. Для поддерживаемой модели она готовит дополнительный граф ONNX для тепловых карт и проверяет его до атомарной замены конфигурации. Повторная установка использует проверенные файлы текущей версии. Если веса или манифест изменились, экспортируйте их под новым идентификатором версии.

Если при запуске заданы `MODEL_PATH` и `MODEL_VERSION`, обновите их для новой версии или уберите переопределения. Для Compose пересоздайте экземпляр API и выполните проверку. При локальном запуске перезапустите Gradle `bootRun` с обновлённым окружением.

```bash
docker compose -p busi-serving -f compose.serving.yaml up -d --build --force-recreate --wait api
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/model-info
curl --fail-with-body -F 'file=@scan.png;type=image/png' http://127.0.0.1:8000/api/v1/predict
```

Сверьте `model_version` в двух последних ответах с выбранным экспортом. Если проверка не прошла, выполните `model_prep.prepare_model` с предыдущим ZIP, восстановите прежние значения переменных и повторите перезапуск и проверки.

Маршруты и контракт HTTP описаны в [архитектуре](../docs/architecture.md). Предупреждение об исследовательском назначении и тепловые карты относятся к контракту приложения. Параметры измерений и результаты доступны в [отчёте о производительности](benchmark.md).
