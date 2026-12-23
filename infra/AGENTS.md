# Инфраструктура

- Запускайте команды Compose из корня. В `Makefile` для serving используется `docker compose --project-directory . -p busi-serving -f infra/compose.serving.yaml`. Для проверки конфигурации добавьте к этой команде `config --quiet`.
- При изменении сервиса проверьте связанные файлы Compose, Dockerfile, переменные из `../.env.example` и применимые Kubernetes-манифесты. Контексты сборки и порядок запуска сверяйте с Compose.
- Для изменения версии модели согласуйте `triton/catalog.json`, каталог версии, `config.pbtxt` и указатель `model.onnx.dvc`. Команда `make pull-triton` восстанавливает ONNX по указателям; `make up` вызывает её для стека serving.
- Для Kubernetes используйте инструкции в [k8s/README.md](k8s/README.md). При изменении имён метрик или лейблов проверьте запросы Prometheus, правила оповещений и панели Grafana.
