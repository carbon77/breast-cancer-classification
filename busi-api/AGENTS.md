# HTTP API

- Точка входа FastAPI находится в `src/busi_api/app.py`. Сохраняйте согласованность HTTP-контракта с [README.md](README.md) и клиентом `frontend/busi_ui/http_client.py`.
- При изменении прогнозирования проверьте быстрый ответ и путь с `202`, `Location`, `status_url` и последующим GET результата. Учитывайте повторную отправку с тем же `X-Job-ID`. Этот UUID даёт доступ к результату, поэтому его следует исключать из новых диагностических сообщений.
- Проверяйте совместимость проверок загрузки с общими лимитами в `busi-core/src/busi_core/images/limits.py` и с воркером. Общие операции с Kafka и PostgreSQL меняйте в `busi-core/`.
- Запускайте `uv run --locked pytest tests/test_serving.py tests/test_tracing.py` из корня. Для проверки запущенного стека используйте сценарий из [README.md](README.md).
