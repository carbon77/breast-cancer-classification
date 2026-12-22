# API инференса

## Запуск через Docker Compose

Подготовьте артефакт и запустите FastAPI и Streamlit из корня проекта.

```sh
make up
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/model-info
curl --fail-with-body -F 'file=@scan.png' http://127.0.0.1:8000/api/v1/predict
make down
```

`make up` открывает API на `127.0.0.1:8000` и запускает [интерфейс Streamlit](../frontend/README.md) на `127.0.0.1:8501`. Стек сервинга использует отдельный Compose-проект от MLflow. Если порт 8000 занят, задайте другой через `SERVING_PORT`, например `SERVING_PORT=18000 make up`.

## Очередь заданий

В Compose `busi-api` принимает HTTP-запросы от внешних интеграций. Streamlit самостоятельно отправляет задания в тот же топик Kafka и получает ответы в собственном топике. Воркер выбирает модель в начале обработки задания и передаёт тензор в Triton.
[HTTP API](../busi-api/) и [воркер](../busi-worker/) — отдельные Python-проекты. У каждого собственные зависимости, `uv.lock`, Dockerfile и точка входа FastAPI. Модель, препроцессинг, постпроцессинг и тепловые карты находятся в `busi-worker/src/busi_worker/`. Оба сервиса используют [busi-messaging](../busi-messaging/) для работы с очередями и хранилищем результатов.

Для запуска отдельных процессов из корня репозитория задайте `KAFKA_BOOTSTRAP_SERVERS` и `DATABASE_URL`, доступные с хоста. API и воркер используют `TRITON_URL` (в Compose `http://triton:8000`) и `TRITON_CATALOG` (в Compose `/models/catalog.json`).

```sh
uv run --project busi-api --locked uvicorn busi_api.app:app --port 8000
uv run --project busi-worker --locked uvicorn busi_worker.app:app --port 8001
```

Чтобы поднять две реплики, выполните из корня:

```sh
docker compose --project-directory . -p busi-serving -f infra/compose.serving.yaml up -d --build --scale busi-worker=2
```

API ждёт готовый прогноз до `PREDICT_WAIT_SECONDS` (8 секунд) или
`HEATMAP_WAIT_SECONDS` (55 секунд). Ответ `202` содержит адрес в `Location`
и поле `status_url`. GET по этому адресу возвращает `202` во время обработки,
готовый прогноз или окончательную ошибку. Чтобы пережить потерю HTTP-ответа,
клиент может создать случайный UUID перед загрузкой и передать его в
`X-Job-ID`. Тогда результат доступен по `/api/v1/results/{UUID}`.
Этот идентификатор даёт доступ к результату. HTTP-клиент может создать его отдельно от идентификатора журнала запросов.

### Контракт Kafka

Compose поднимает один узел Apache Kafka в режиме KRaft с ролями брокера и контроллера.
Контейнеры подключаются к `kafka:29092`, клиенты на хосте — к `localhost:9092`
(порт задаёт `BUSI_KAFKA_PORT`). Для локальных клиентов адрес переопределяет
`KAFKA_BOOTSTRAP_SERVERS`.

Сервис `kafka-init` создаёт топик `busi.jobs` с шестью партициями и два
однопартиционных топика ответов — `busi.reply.api` и `busi.reply.streamlit`.
Внешнему отправителю нужен собственный заранее созданный топик `busi.reply.<имя>`.
До отправки запомните конечный offset партиции 0 своего топика ответов.

| Поле записи в `busi.jobs` | Значение |
| --- | --- |
| Ключ | Строковый UUID задания в UTF-8 |
| Значение | Байты исходного PNG, до 10 МиБ |
| Заголовок `reply_to` | Имя топика отправителя в UTF-8 |
| Заголовок `include_heatmap` | `true` или `false` в UTF-8, по умолчанию `false` |

Читайте ответы начиная с сохранённого offset и сопоставляйте запись по UUID.
Значение ответа — JSON с полями `status` и `result`. Воркеры входят в группу
`busi-workers`. Каждый воркер фиксирует следующий offset после сохранения
итога в PostgreSQL и подтверждения публикации ответа. При повторной доставке
используется сохранённый результат. Отправитель может получить дубликат ответа.
Результаты хранятся в PostgreSQL месяц. Для записей в топиках Compose задаёт
срок хранения одни сутки. Перед переключением со старого брокера дождитесь
обработки накопленных заданий: их автоматический перенос не предусмотрен.

Prometheus получает от `kafka-exporter` отставание группы воркеров и позиции
партиций. Сами воркеры публикуют число попыток и количество завершённых заданий
по исходу (`busi_worker_attempts_total`, `busi_worker_jobs_total`).

## Миграции PostgreSQL

Compose запускает одноразовый сервис `migrate` с dbmate перед API и воркерами.
Версии хранятся в таблице `schema_migrations`. Начальная SQL-миграция
создаёт новую схему или принимает существующие таблицы, сохраняя результаты.

Для следующего изменения добавьте файл `<timestamp>_<name>.sql` в
[`busi-messaging/migrations`](../busi-messaging/migrations/) с секциями
`-- migrate:up` и `-- migrate:down`. Опубликованные миграции сохраняйте без изменений.
Для запуска вне Compose укажите `DATABASE_URL` и выполните из корня:

```sh
dbmate --migrations-dir busi-messaging/migrations --no-dump-schema up
```

Откат начальной миграции удаляет таблицы заданий и метаданных модели.

## Автономный запуск модели в WSL

Команды запускаются из корня проекта.

```bash
make prepare-model
uv run --locked uvicorn busi_api.standalone:app --no-access-log
```

Команда `make prepare-model` восстанавливает `exports/busi-batch.zip` через DVC и извлекает из него конфигурацию, манифест и ONNX в `artifacts/local-inference/serving/`. Для скачивания используйте [настройки доступа к DVC](../README.md#dvc). Архив содержит модель-кандидат, выбранную по validation.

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

В Compose `GET /health` у API проверяет доступность хранилища и соединение с брокером. Воркер начинает обслуживать служебные HTTP-запросы после чтения каталога и подключения к брокеру. `GET /model-info` выводит метаданные выбранной версии, классы и признак `heatmap_available`. `GET /metrics` отдаёт метрики в формате Prometheus. В запросе можно передать UUID через `X-Request-ID`. API возвращает этот идентификатор или создаёт свой и добавляет его в JSON-лог вместе с маршрутом, статусом и длительностью.

[Запуск и проверка стека мониторинга](../docs/observability-plan.md#как-проверить)

Локальная проверка с синтетической ONNX-моделью использует ту же команду, что и CI.

```sh
uv run --locked python -m tests.smoke_api
```

Для сравнения Compose с исходными ONNX запустите отдельный стек и выполните
`uv run --locked python -m tests.verify_triton --api http://127.0.0.1:8000`.
Проверка по очереди переключает все три модели, сравнивает вероятности и пиксели
тепловых карт и восстанавливает первоначальный выбор.

## Настройки и смена модели

В Compose `make up` вызывает `make prepare-triton`: DVC получает три ZIP из S3, подготовка проверяет SHA-256 и создаёт `artifacts/triton/models` и `catalog.json`. Для ручного запуска Compose сначала выполните эту подготовку. Triton стартует без загруженных моделей. По первому заданию воркер загружает последнюю выбранную модель, по умолчанию `baseline`. До первого переключения модель задаёт `TRITON_DEFAULT_MODEL`.

```sh
curl --fail-with-body -X PUT http://localhost:8000/api/v1/models/resnet18/active
curl --fail http://localhost:8000/model-info
```

Доступны `baseline`, `resnet18` и `vit_tiny`. Ручка возвращает метаданные выбранной модели. Во время загрузки новой версии воркеры продолжают работу на прежней. После подтверждения готовности API сохраняет выбор в PostgreSQL и дожидается завершения заданий на старой версии для её выгрузки. При ошибке загрузки API отвечает 503, при неизвестном имени — 404.

### Настройки автономного API

| Переменная | Назначение |
| --- | --- |
| `MODEL_CONFIG_PATH` | Путь к конфигурации сервинга. По умолчанию используется `artifacts/local-inference/serving/config.json`. |
| `MODEL_PATH` | Путь к ONNX. По умолчанию используется файл из манифеста. SHA‑256 проверяется в обоих случаях. |
| `MODEL_VERSION` | Ожидаемая версия при запуске. При несовпадении с манифестом сервис завершает запуск с ошибкой. |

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
make switch-model MODEL_NAME=resnet18
```

`pull-model` скачивает ZIP. `prepare-model` устанавливает модель для автономного запуска. `switch-model` переключает запущенный Compose через HTTP API.

### Ручная установка ZIP

В [02_train_colab.ipynb](../notebooks/02_train_colab.ipynb) выберите `mode=export`, `export_kind=inference` и источник. `selected` берёт итоговую модель из `report`. `run` берёт модель и seed завершённого запуска и помечает манифест как кандидат.

Сохраните ZIP действующей версии для отката. Подготовьте новый экспорт на хосте, пока текущий API обслуживает запросы.

```bash
uv run --locked python -m busi_worker.prepare_model /path/to/new-export.zip
```

Для нестандартного пути конфигурации передайте `--config-path`. Команда проверяет манифест, SHA‑256 и пробное предсказание, затем публикует папку версии и атомарно заменяет конфигурацию. Опубликованная версия допускает повторную установку того же артефакта. Если веса или манифест изменились, экспортируйте их под новым идентификатором версии.

Если при запуске заданы `MODEL_PATH` и `MODEL_VERSION`, обновите их для новой версии или уберите переопределения. При локальном запуске перезапустите Uvicorn с обновлённым окружением.

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/model-info
curl --fail-with-body -F 'file=@scan.png;type=image/png' http://127.0.0.1:8000/api/v1/predict
```

Сверьте `model_version` в двух последних ответах с выбранным экспортом. Если проверка не прошла, выполните `busi_worker.prepare_model` с предыдущим ZIP, восстановите прежние значения переменных и повторите перезапуск и проверки.

Для локальной проверки артефакта можно напрямую вызвать `BusiPredictor`. Он проверяет манифест и SHA-256 файла ONNX и выполняет пробное предсказание в ONNX Runtime на CPU.

```python
from PIL import Image
from busi_worker.inference import BusiPredictor

predictor = BusiPredictor("artifacts/local-inference/serving/config.json")
with Image.open("scan.png") as image:
    result = predictor.predict(image)
```

Маршруты и контракт HTTP описаны в [архитектуре](../docs/architecture.md). Предупреждение об исследовательском назначении и тепловые карты относятся к контракту приложения. Параметры измерений и результаты доступны в [отчёте о производительности](benchmark.md).
