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

## Доступ к приложению через Gateway API

После запуска приложения и Argo CD установите Gateway API и NGINX Gateway Fabric 2.4.2 через Helm. Gateway использует внутренний Service `ClusterIP`. Префикс `/api` направляется в `api:8000` с сохранением пути запроса. Маршрут `/` обслуживает Streamlit через `frontend:8501`. NGINX принимает тело запроса до 11 МиБ, чтобы через него можно было загрузить PNG размером до 10 МиБ.

```sh
kubectl --context minikube apply --server-side -k "https://github.com/nginx/nginx-gateway-fabric/config/crd/gateway-api/standard?ref=v2.4.2"
kubectl --context minikube wait --for=condition=Established crd/gatewayclasses.gateway.networking.k8s.io crd/gateways.gateway.networking.k8s.io crd/httproutes.gateway.networking.k8s.io --timeout=90s
helm upgrade --install ngf oci://ghcr.io/nginx/charts/nginx-gateway-fabric --version 2.4.2 --namespace nginx-gateway --create-namespace --kube-context minikube -f infra/k8s/gateway/nginx-values.yaml --wait --timeout 5m
kubectl --context minikube apply --server-side -f infra/k8s/argocd/gateway.yaml
```

В Argo CD выполните **Sync** для `busi-gateway`. В его дереве появятся Gateway `busi-web` и маршруты `fastapi` и `streamlit`. После слияния PR укажите `master` в `spec.source.targetRevision` приложения `busi-gateway`.

```sh
kubectl --context minikube -n busi-serving wait --for=condition=Programmed gateway/busi-web --timeout=180s
kubectl --context minikube -n busi-serving port-forward service/busi-web-nginx 8081:80
```

Откройте [Streamlit через Gateway](http://127.0.0.1:8081).

Чтобы отправить PNG из браузера, откройте [Swagger UI](http://127.0.0.1:8081/api/docs), выберите `POST /api/v1/predict`, нажмите **Try it out**, загрузите файл и нажмите **Execute**. Swagger UI загружает схему с [того же Gateway](http://127.0.0.1:8081/openapi.json).

В другом терминале можно отправить PNG напрямую в FastAPI.

```sh
curl --fail-with-body -F 'file=@scan.png;type=image/png' http://127.0.0.1:8081/api/v1/predict
```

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
