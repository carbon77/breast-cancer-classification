.DEFAULT_GOAL := help
RUN := uv run --locked
STACK ?= serving
COMPOSE := docker compose --project-directory .
SERVING_COMPOSE := $(COMPOSE) -p busi-serving -f infra/compose.serving.yaml
COMPOSE_serving := $(SERVING_COMPOSE)
COMPOSE_mlflow := $(COMPOSE) -f infra/compose.mlflow.yaml
COMPOSE_observability := $(SERVING_COMPOSE) -f infra/compose.observability.yaml
COMPOSE_all := $(COMPOSE) -f infra/compose.all.yaml
STACK_COMPOSE = $(or $(COMPOSE_$(STACK)),$(error Unknown STACK '$(STACK)'. Choose serving, mlflow, observability, or all))
K8S_PROFILE ?= minikube
K8S_DEPLOYMENT ?= api
K8S_APPS ?= fastapi streamlit busi-gateway
KUBECTL := kubectl --context "$(K8S_PROFILE)"
SERVING_KUBECTL := $(KUBECTL) -n busi-serving
ARGOCD_KUBECTL := $(KUBECTL) -n argocd
ARGOCD := $(ARGOCD_KUBECTL) exec statefulset/argocd-application-controller -- argocd
NGINX_GATEWAY_VERSION := 2.4.2
MODEL_RELEASE ?=
DVC_REMOTE ?=
MODEL_ARCHIVE = exports/$(or $(strip $(MODEL_RELEASE)),busi-batch).zip
DVC_REMOTE_OPTION = $(if $(strip $(DVC_REMOTE)),-r "$(DVC_REMOTE)")
require-model-release = $(if $(strip $(MODEL_RELEASE)),,$(error Usage: make $@ MODEL_RELEASE=<version>))
.PHONY: help install pull push download prepare add-model push-model pull-model prepare-model switch-model lint test up down verify-dvc clean clean-preview
.PHONY: up-streamlit
.PHONY: k8s-start k8s-stop k8s-deploy k8s-status k8s-logs k8s-argocd-install k8s-gateway-install k8s-sync k8s-forward k8s-argocd-forward

help:
	@$(info Usage: make [target])
	@$(info )
	@$(info Setup and data:)
	@$(info   install        Install project dependencies from uv.lock)
	@$(info   pull           Restore the BUSI dataset from DVC (Yandex Object Storage, S3))
	@$(info   push           Upload the BUSI dataset to DVC (Yandex Object Storage, S3))
	@$(info   download       Download BUSI from Kaggle and prepare the dataset)
	@$(info   prepare        Prepare the local BUSI dataset and generated artifacts)
	@$(info )
	@$(info Model releases:)
	@$(info   add-model      Track exports/<version>.zip with DVC. Set MODEL_RELEASE)
	@$(info   push-model     Publish the selected release to DVC. Set MODEL_RELEASE)
	@$(info   pull-model     Restore the selected release from DVC. Set MODEL_RELEASE)
	@$(info   prepare-model  Restore and install MODEL_RELEASE or the original batch ZIP)
	@$(info   prepare-triton Restore the three DVC releases and build the Triton repository)
	@$(info   switch-model   Select MODEL_NAME in Triton through the running API)
	@$(info   Set DVC_REMOTE=local to use the local DVC remote)
	@$(info )
	@$(info Validation:)
	@$(info   lint           Check Python lint and formatting)
	@$(info   test           Run pytest. Extra options via PYTEST_ARGS)
	@$(info )
	@$(info Docker Compose:)
	@$(info   up             Build and start the selected stack)
	@$(info   up-streamlit   Start Streamlit, worker and their dependencies)
	@$(info   down           Stop the selected stack)
	@$(info   STACK=serving (default), mlflow, observability (includes serving), or all)
	@$(info   Example: make up STACK=all)
	@$(info )
	@$(info Minikube and Kubernetes:)
	@$(info   k8s-start           Start the Minikube profile)
	@$(info   k8s-stop            Stop the Minikube profile)
	@$(info   k8s-deploy          Bootstrap FastAPI and Streamlit from Docker Hub)
	@$(info   k8s-argocd-install  Install Argo CD and register the serving apps)
	@$(info   k8s-gateway-install Install NGINX Gateway Fabric and register busi-gateway)
	@$(info   k8s-sync            Sync the apps in K8S_APPS from Git via Argo CD)
	@$(info   k8s-status          Show serving deployments, pods and services)
	@$(info   k8s-logs            Show recent logs from K8S_DEPLOYMENT=api or frontend)
	@$(info   k8s-forward         Forward the NGINX Gateway to localhost:8081)
	@$(info   k8s-argocd-forward  Forward Argo CD to localhost:8080)
	@$(info   K8S_PROFILE=minikube selects both the profile and Kubernetes context)
	@$(info )
	@$(info Data integrity:)
	@$(info   verify-dvc     Verify dataset and binary artifact recovery via local DVC storage)
	@$(info )
	@$(info Cleanup:)
	@$(info   clean-preview  Show which local data and artifacts clean would remove)
	@$(info   clean          Remove local data and artifacts, preserving splits and DVC pointers)
	@$(info )
	@$(info   help           Show this help (also the default target))
	@$(info )
	@$(info Typical workflow: make install, make pull, make prepare)
	@$(info First download from Kaggle: make install, make download)

install:
	uv sync --locked

pull:
	$(RUN) dvc pull data/busi.dvc

push:
	$(RUN) dvc push data/busi.dvc

download:
	$(RUN) python -m busi.prepare --kaggle

prepare:
	$(RUN) python -m busi.prepare

add-model:
	$(require-model-release)
	$(RUN) dvc add "$(MODEL_ARCHIVE)"

push-model:
	$(require-model-release)
	$(RUN) dvc push $(DVC_REMOTE_OPTION) "$(MODEL_ARCHIVE).dvc"

pull-model:
	$(require-model-release)
	$(RUN) dvc pull $(DVC_REMOTE_OPTION) "$(MODEL_ARCHIVE).dvc"

prepare-model:
	$(RUN) dvc pull $(DVC_REMOTE_OPTION) "$(MODEL_ARCHIVE).dvc"
	$(RUN) python -m busi_worker.prepare_model "$(MODEL_ARCHIVE)" $(if $(strip $(MODEL_RELEASE)),--expected-version "$(MODEL_RELEASE)")

TRITON_RELEASES := baseline-seed42-3b63f4c803c24ebe-548549b41d33bebe \
	resnet18-seed42-e96546fe02b8e41c-ab180ffef3817d2b \
	vit_tiny-seed42-02697e6eab06d4f5-2b884fa97f13568a
TRITON_POINTERS := $(addprefix exports/,$(addsuffix .zip.dvc,$(TRITON_RELEASES)))
.PHONY: prepare-triton
prepare-triton:
	$(RUN) dvc pull $(DVC_REMOTE_OPTION) $(TRITON_POINTERS)
	$(RUN) python -m busi_worker.prepare_triton $(TRITON_POINTERS:.dvc=)

switch-model:
	$(if $(filter $(MODEL_NAME),baseline resnet18 vit_tiny),,$(error Set MODEL_NAME to baseline, resnet18 or vit_tiny))
	curl --fail-with-body -X PUT http://localhost:$${SERVING_PORT:-8000}/api/v1/models/$(MODEL_NAME)/active

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .

test:
	$(RUN) pytest $(PYTEST_ARGS)

up: $(if $(filter serving observability all,$(STACK)),prepare-triton)
	$(STACK_COMPOSE) up -d --build --wait

up-streamlit: prepare-triton
	$(SERVING_COMPOSE) up -d --build --wait frontend busi-worker

down:
	$(STACK_COMPOSE) down

k8s-start:
	minikube start -p "$(K8S_PROFILE)"

k8s-stop:
	minikube stop -p "$(K8S_PROFILE)"

k8s-deploy:
	$(KUBECTL) apply --server-side -k infra/k8s/registry
	$(SERVING_KUBECTL) rollout status deployment/api deployment/frontend --timeout=300s

k8s-argocd-install:
	$(KUBECTL) apply --server-side -k infra/k8s/argocd
	$(KUBECTL) wait --for=condition=Established crd/applications.argoproj.io crd/appprojects.argoproj.io --timeout=90s
	$(KUBECTL) apply --server-side -f infra/k8s/argocd/application.yaml
	$(ARGOCD_KUBECTL) wait --for=condition=Available deployment --all --timeout=300s
	$(ARGOCD_KUBECTL) rollout status statefulset/argocd-application-controller --timeout=300s

k8s-gateway-install:
	$(KUBECTL) apply --server-side -k "https://github.com/nginx/nginx-gateway-fabric/config/crd/gateway-api/standard?ref=v$(NGINX_GATEWAY_VERSION)"
	$(KUBECTL) wait --for=condition=Established crd/gatewayclasses.gateway.networking.k8s.io crd/gateways.gateway.networking.k8s.io crd/httproutes.gateway.networking.k8s.io --timeout=90s
	helm upgrade --install ngf oci://ghcr.io/nginx/charts/nginx-gateway-fabric --version $(NGINX_GATEWAY_VERSION) --namespace nginx-gateway --create-namespace --kube-context "$(K8S_PROFILE)" -f infra/k8s/gateway/nginx-values.yaml --wait --timeout 5m
	$(KUBECTL) apply --server-side -f infra/k8s/argocd/gateway.yaml

k8s-sync:
	$(ARGOCD) app sync $(K8S_APPS) --core --timeout 300

k8s-status:
	$(SERVING_KUBECTL) get deployments,pods,services

k8s-logs:
	$(SERVING_KUBECTL) logs "deployment/$(K8S_DEPLOYMENT)" --tail=100

k8s-forward:
	$(SERVING_KUBECTL) wait --for=condition=Programmed gateway/busi-web --timeout=180s
	$(SERVING_KUBECTL) port-forward service/busi-web-nginx 8081:80

k8s-argocd-forward:
	$(ARGOCD_KUBECTL) port-forward service/argocd-server 8080:443

verify-dvc:
	$(RUN) python -m tests.verify_dvc

clean-preview:
	uv run --no-sync scripts/clean.py --dry-run

clean:
	uv run --no-sync scripts/clean.py
