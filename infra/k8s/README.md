# FastAPI и Streamlit в Minikube

Команды выполняются из корня репозитория. Понадобятся Minikube и `kubectl`. В примерах профиль и контекст называются `minikube`. Для другого профиля замените это имя в параметрах `-p` и `--context`.

## Запуск из Docker Hub

Для запуска образы FastAPI и Streamlit должны быть опубликованы в Docker Hub. Манифесты ссылаются на образы из приватного репозитория [mogh03/busi-serving](https://hub.docker.com/r/mogh03/busi-serving) по digest.

Для доступа к приватному репозиторию нужен локальный файл `infra/k8s/registry/.env.registry` с Docker config JSON и токеном на чтение. Kustomize создаёт из него Secret `busi-registry` для обоих Deployment.

```sh
minikube start -p minikube
kubectl --context minikube apply --server-side -k infra/k8s/registry
kubectl --context minikube -n busi-serving rollout status deployment/api --timeout=300s
kubectl --context minikube -n busi-serving rollout status deployment/frontend --timeout=300s
```

При пересоздании Minikube повторите эти команды. Если срок токена истёк, обновите локальный `.env.registry` перед применением манифестов.

## Восстановление Argo CD

Сначала запустите сервисы [из Docker Hub](#запуск-из-docker-hub), чтобы создать общий ConfigMap и Secret `busi-registry`. Затем установите Argo CD v3.6.7 и зарегистрируйте приложения.

```sh
kubectl --context minikube apply --server-side -k infra/k8s/argocd
kubectl --context minikube wait --for=condition=Established crd/applications.argoproj.io crd/appprojects.argoproj.io --timeout=90s
kubectl --context minikube apply --server-side -f infra/k8s/argocd/application.yaml
kubectl --context minikube -n argocd wait --for=condition=Available deployment --all --timeout=300s
kubectl --context minikube -n argocd rollout status statefulset/argocd-application-controller --timeout=300s
kubectl --context minikube -n argocd port-forward service/argocd-server 8080:443
```

Откройте [Argo CD](https://localhost:8080) и войдите как `admin`. Начальный пароль хранится в Secret `argocd-initial-admin-secret`. Выполните **Sync** отдельно для `fastapi` и `streamlit` и проверьте, что оба приложения показаны как `Synced` и `Healthy`. [Документация по первому входу](https://argo-cd.readthedocs.io/en/release-3.6/getting_started/#4-log-in-using-the-cli)

Argo CD читает `infra/k8s/docker-hub/api` для `fastapi` и `infra/k8s/docker-hub/frontend` для `streamlit`. В каждом приложении видны Deployment, Service и ReplicaSet, созданные Deployment. Через `fastapi` также синхронизируются общий Namespace `busi-serving` и ConfigMap `busi-serving-config`.

Secret `busi-registry` создаётся из локального файла через `infra/k8s/registry` и отображается в `fastapi` как внешний ресурс. После слияния PR укажите `master` в `spec.source.targetRevision` обоих приложений.

## Запуск с локальными образами

Для локальной сборки понадобится Docker с BuildKit.

Подготовьте модель командой `make prepare-model` или установите локальный ZIP по [инструкции для API](../../serving/README.md#ручная-установка-zip). Если нужная версия уже установлена в `artifacts/local-inference/serving/`, используйте её. FastAPI загружает конфигурацию, манифест и ONNX из образа при запуске.

```sh
minikube start -p minikube
docker build --target kubernetes --build-context serving-model=artifacts/local-inference/serving -f infra/docker/serving/Dockerfile -t busi-api:local .
docker build -f infra/docker/frontend/Dockerfile -t busi-frontend:local .
minikube -p minikube image load --overwrite busi-api:local
minikube -p minikube image load --overwrite busi-frontend:local
kubectl --context minikube apply -k infra/k8s
kubectl --context minikube -n busi-serving rollout status deployment/api --timeout=120s
kubectl --context minikube -n busi-serving rollout status deployment/frontend --timeout=120s
```

После пересборки с тегом `:local` повторно загрузите обновлённый образ и перезапустите соответствующий Deployment. Например, для новой модели выполните `kubectl --context minikube -n busi-serving rollout restart deployment/api`.

## Проверка

Запустите проброс порта и откройте [Streamlit](http://127.0.0.1:8501). Загрузите тестовый PNG и проверьте, что интерфейс показывает результат и версию модели.

```sh
kubectl --context minikube -n busi-serving port-forward service/frontend 8501:8501
```

Проверка Streamlit доступна по адресу `http://127.0.0.1:8501/_stcore/health`. Для прямой проверки API запустите в отдельном терминале `kubectl --context minikube -n busi-serving port-forward service/api 8000:8000`. Используйте `/health` и `/model-info`.
