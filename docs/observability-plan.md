# План внедрения наблюдаемости

Дашборд показывает доступность приложения и время ответа. Трассы в Grafana Explore показывают, на каком этапе конкретного запроса возникла задержка или ошибка. Стек мониторинга опирается на практическую работу 15 «Мониторинг, Grafana».

## Какие метрики собирать

| Уровень | Что собирать и зачем |
| --- | --- |
| Цель проекта | Проверять сценарий целиком: пользователь загружает открытый снимок BUSI и видит класс, три оценки и версию модели. Использовать для приёмки стенда. |
| Пользовательский сценарий | Считать успешные ответы на классификацию, отклонённые загрузки по HTTP 4xx и долю доступных карт среди запросов на карту. Это показатели API. Ошибки, которые Streamlit видит до отправки файла, проверять отдельно в интерфейсе. |
| API и UI | Проверять готовность обоих сервисов. Для `POST /api/v1/predict` собирать число запросов в секунду, долю HTTP 5xx и p95 времени ответа отдельно с картой и без неё. p95 — время, в которое укладывается 95% запросов. Отдельно измерять среднее и p95 для препроцессинга и предсказания вместе, до построения карты. |
| Модель и данные | Показывать текущую версию, сколько раз модель выбрала каждый класс, и распределение максимальной выходной оценки. Для валидных снимков собирать ширину и высоту по диапазонам. Считать эти распределения по запросам без карты, чтобы повторный запрос из Streamlit не учитывал снимок второй раз. |
| Ресурсы | Собирать CPU и память процесса FastAPI в контейнере. Эти графики помогают проверить, совпал ли рост задержки с ростом нагрузки. |

Macro-F1 и Recall `malignant` остаются в отчётах MLflow по размеченной выборке. Для входящих запросов пока нет проверенных меток. Изменения в выходных оценках и классах — повод проверить состав входных данных. [Цели и метрики проекта](goals-metrics-success-criteria.md#4-иерархия-метрик)

## Что поднять через Docker Compose

Стек `observability` объединяет `infra/compose.observability.yaml` и `infra/compose.serving.yaml`, чтобы Prometheus мог обращаться к API и Streamlit в сети Compose. Стек `all` дополнительно запускает MLflow и PostgreSQL.

| Сервис | Роль |
| --- | --- |
| Prometheus | Каждые 15 секунд собирает метрики с `api:8000/metrics` и результаты проверок Blackbox Exporter. Считает правила алертов. Интерфейс на `127.0.0.1:9090`. |
| Blackbox Exporter | Проверяет HTTP-ответы `http://api:8000/health` и `http://frontend:8501/_stcore/health`. Доступен внутри сети Compose на `blackbox-exporter:9115`. |
| Grafana | Показывает дашборд BUSI из Prometheus и трассы из Tempo в Explore. Интерфейс на `127.0.0.1:3000`. |
| Tempo | Принимает трассы от Streamlit и FastAPI по OTLP/HTTP внутри сети Compose и хранит их в именованном томе 24 часа. |
| Alertmanager | Получает алерты от Prometheus и группирует их. На первом этапе проверяем срабатывание в интерфейсе на `127.0.0.1:9093`. |

Закрепить версии образов. Хранить конфиги Prometheus, правила, источник данных и дашборд Grafana в Git. Подключить тома для данных Prometheus, Grafana и Alertmanager. [HTTP-пробы Prometheus](https://prometheus.io/docs/guides/multi-target-exporter/) · [Конфигурация Grafana](https://grafana.com/docs/grafana/latest/administration/provisioning/) · [Alertmanager](https://prometheus.io/docs/alerting/latest/alertmanager/)

## Порядок внедрения

1. **Метрики API.** Добавить `prometheus-client` и `GET /metrics`. Записывать количество запросов по коду ответа и время ответа в гистограмму. Разделять запросы по признаку `include_heatmap`. Для карты учитывать отдельно успешную классификацию и факт построения карты, поскольку HTTP 200 возможен и при `heatmap.available=false`.
2. **Логи.** Streamlit создаёт UUID и передаёт его в `X-Request-ID` для каждого вызова API. FastAPI использует корректный UUID или создаёт свой и возвращает его в заголовке ответа. В JSON-лог писать идентификатор, маршрут, статус и длительность. В метрики и логи не включать снимки, имена файлов и содержимое запроса. Идентификатор запроса остаётся вне метрик.
3. **Дашборд.** Сверху показать готовность API и UI, затем частоту запросов, 4xx, 5xx и p95. Ниже разместить доступность карт, версию модели, распределения предсказаний, CPU и память. При отсутствии запросов показывать отсутствие данных для задержки и доли ошибок.
4. **Алерты.** Начать с трёх условий. API или UI недоступны больше минуты. Доля 5xx выше 5% или p95 классификации без карты выше 3 секунд держатся пять минут. Для двух алертов по запросам считать метрику по пятиминутному окну и требовать хотя бы 20 запросов за это окно для соответствующей метрики. Ошибки загрузки 4xx вывести отдельно. Добавить тесты правил через `promtool`.

## Как проверить

Подготовьте артефакт модели по [инструкции запуска API](../serving/README.md#запуск-через-docker-compose). Для проверки используйте открытые снимки BUSI. Выполните команды из корня проекта.

```powershell
docker compose --project-directory . -p busi-serving -f infra/compose.serving.yaml -f infra/compose.observability.yaml config --quiet
make up STACK=observability
```

Чтобы остановить стек, выполните `make down STACK=observability`.

Откройте [дашборд BUSI](http://127.0.0.1:3000/d/busi-observability), [цели Prometheus](http://127.0.0.1:9090/targets) и [Alertmanager](http://127.0.0.1:9093). Grafana создаёт источник данных и дашборд при старте. При первом входе в новую Grafana используйте `admin` / `admin` и задайте пароль. Метрики CPU и памяти процесса доступны в Linux-контейнере.

### Трассы в Grafana Explore

Запустите `make up STACK=observability` или `make up STACK=all`. Оба стека включают экспорт трасс по адресу `http://tempo:4318/v1/traces` и автоматически настраивают источник `busi-tempo`. В стеке `serving` трассировка по умолчанию выключена. Экспорт идёт в фоне, поэтому при недоступности Tempo классификация продолжает работать. [Конфигурация Tempo](https://grafana.com/docs/tempo/latest/configuration/) · [Настройка источника Tempo](https://grafana.com/docs/grafana/latest/datasources/tempo/configure-tempo-data-source/)

Загрузите PNG в [Streamlit](http://127.0.0.1:8501) и нажмите **Классифицировать**. Откройте [Grafana Explore](http://127.0.0.1:3000/explore) и выберите источник **busi-tempo**. Экспорт может занять несколько секунд.

- Для поиска по сервису и маршруту выберите **TraceQL**, выполните запрос ниже и откройте нужную строку результатов.

  ```traceql
  { resource.service.name = "busi-api" && span.http.route = "/api/v1/predict" }
  ```

- Для поиска конкретного запроса выполните команду ниже. Найдите строку с нужным `request_id`, скопируйте `trace_id`, выберите в Explore режим **Trace ID**, вставьте идентификатор и выполните запрос.

  ```powershell
  docker compose --project-directory . -p busi-serving -f infra/compose.serving.yaml -f infra/compose.observability.yaml logs --tail=50 frontend api
  ```

Для стека `all` используйте `docker compose --project-directory . -f infra/compose.all.yaml logs --tail=50 frontend api`. Вызов из Streamlit содержит клиентский спан `busi-frontend`, серверный спан `busi-api` и дочерние этапы обработки PNG и инференса. Последующий запрос тепловой карты создаёт отдельную трассу. В логах каждого вызова Streamlit и API совпадают `trace_id` и `request_id`. [Режимы запросов в Explore](https://grafana.com/docs/grafana/latest/datasources/tempo/query-editor/)

Страница **Drilldown → Traces** строит графики запросами TraceQL Metrics. Для них Tempo запускает генератор с процессором `local-blocks`. Если стек уже работал до добавления этой настройки, перезапустите Tempo и отправьте новый запрос на классификацию.

```powershell
docker compose --project-directory . -p busi-serving -f infra/compose.serving.yaml -f infra/compose.observability.yaml restart tempo
```

Для стека `all` выполните `docker compose --project-directory . -f infra/compose.all.yaml restart tempo`.

### Проверка метрик и алертов

Проверка правил из корня проекта в PowerShell.

```powershell
docker compose --project-directory . -p busi-serving -f infra/compose.serving.yaml -f infra/compose.observability.yaml exec -T prometheus promtool check config /etc/prometheus/prometheus.yml
docker run --rm --mount "type=bind,source=$($PWD.Path)/infra/observability/prometheus,target=/config,readonly" --workdir /config --entrypoint /bin/promtool prom/prometheus:v3.17.0 test rules alerts.test.yml
```

| Действие | Ожидаемый результат |
| --- | --- |
| Открыть `http://127.0.0.1:8000/metrics`, Prometheus Targets и Grafana. | API отдаёт метрики, цели в Prometheus доступны, обе HTTP-пробы дают `probe_success = 1`. |
| Загрузить валидный PNG в Streamlit и запросить карту для модели, которая её поддерживает. | Интерфейс показывает результат и карту. В Grafana видны успешные запросы с картой и без неё. В логах каждого вызова Streamlit и API совпадает `request_id`. |
| Отправить повреждённый PNG напрямую в `POST /api/v1/predict`. | API отвечает 400, счётчик 4xx растёт, обе пробы остаются успешными. |
| Отправить серию валидных запросов на классификацию без карты. | В Grafana появляются ненулевые частота запросов и p95. Правила 5xx и p95 отдельно проверяются через `promtool` на данных выше и ниже порогов. |
| Остановить сервис `api` командой `stop api` с теми же параметрами Compose, затем запустить через `start api`. | Проба API возвращает 0. После выдержки в Alertmanager появляется алерт. После запуска проба снова возвращает 1, алерт закрывается. |

Для остановки стенда выполнить `down` с теми же параметрами Compose. Именованные тома сохранят данные для следующего запуска.
