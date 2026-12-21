# Архитектура системы

## Решение

Обучение и serving разделены. Обучающий код выполняется в GPU-среде (Google Colab или Kaggle Notebook) и не запускается при веб-запросе. Веб-приложение состоит из Streamlit UI и отдельного Spring Boot backend: Streamlit не загружает модель и не вызывает inference-модуль напрямую.

```text
Пользователь
    |
    v
Streamlit UI
(загрузка, preview, результат, heatmap, disclaimer)
    |
    | HTTP multipart/form-data
    v
Spring Boot backend
(/api/v1/predict)
    |
    v
Inference service
(валидация -> preprocessing -> predict -> explain)
    |
    +--> Загруженный ONNX-артефакт выбранной модели
    |
    v
Результат классификации + необязательная тепловая карта
    |
    v
Streamlit UI
(класс, оценки, наложение heatmap и предупреждение)
```

При запуске backend один раз загружает ONNX-модель и параметры препроцессинга из манифеста. Запрос синхронно получает результат классификации одного снимка. Spring MVC выполняет синхронные запросы к CPU-сессиям ONNX Runtime. Команда `make prepare-model` заранее генерирует дополнительные графы для тепловых карт. Результаты измерений приведены в [отчёте о производительности](../serving/benchmark.md). Тепловые карты строятся по промежуточным выходам ONNX. Для Baseline CNN и ResNet‑18 используется Grad-CAM с весами линейной головы, для ViT Tiny — Attention Rollout.

## Логические компоненты

| Каталог | Ответственность |
| --- | --- |
| `data/`, `exports/` | Указатели DVC на исходные данные и экспорты моделей. |
| `frontend/busi/` | Проверка BUSI, разбиение и загрузка данных. |
| `notebooks/` | EDA, обучение, оценка и экспорт моделей. |
| `serving/` | Spring Boot, проверка изображений, загрузка ONNX, инференс и тепловые карты. |
| `frontend/` | Streamlit, подготовка моделей, HTTP-клиент и отображение результатов. |
| `docker/` | Образы API, Streamlit и MLflow. Локальный запуск описан в файлах Compose. |
| `serving/src/test/`, `frontend/tests/` | Тесты preprocessing, контракта предсказания, explainability и ошибок загрузки. |

## HTTP API

| Endpoint | Назначение | Успешный ответ |
| --- | --- | --- |
| `GET /health` | Проверка готовности после загрузки модели и пробного предсказания. | JSON с `status: ok`. |
| `GET /model-info` | Получение метаданных загруженной модели. | JSON с `model_name`, `model_version`, `classes` и `heatmap_available`. |
| `POST /api/v1/predict` | Принимает PNG в поле `file` формы `multipart/form-data` и запускает классификацию. | JSON с `predicted_class`, `probabilities` и `model_version`. |
| `GET /docs` | Интерактивная документация Swagger UI. | Страница с примерами и отправкой запросов. |
| `GET /openapi.json` | Машиночитаемый контракт API. | Схема OpenAPI. |

При `include_heatmap=true` API добавляет объект `heatmap`. Для готовой карты он содержит `available: true`, `method`, `format: "png"` и `image_base64`. Если карту построить не удалось, объект содержит `available: false`, и классификация остаётся в ответе. Интерфейс запрашивает карту после классификации и сверяет класс и версию модели перед показом наложения.

Backend проверяет формат и декодирование PNG. Лимиты составляют 10 МиБ на файл, 11 МиБ на multipart-запрос и 16 мегапикселей на изображение. При ошибке загрузки клиент получает код HTTP и краткое описание. CORS настраивается только при необходимости. Процесс обновления и отката описан в [документации serving](../serving/README.md#настройки-и-смена-модели).
