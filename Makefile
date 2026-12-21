.DEFAULT_GOAL := help
RUN := uv run --project frontend --locked
ifeq ($(OS),Windows_NT)
GRADLE := .\serving\gradlew.bat -p serving
else
GRADLE := sh serving/gradlew -p serving
endif
STACK ?= serving
SERVING_COMPOSE := docker compose -p busi-serving -f compose.serving.yaml
COMPOSE_serving := $(SERVING_COMPOSE)
COMPOSE_mlflow := docker compose -f compose.mlflow.yaml
COMPOSE_observability := $(SERVING_COMPOSE) -f compose.observability.yaml
COMPOSE_all := docker compose -f compose.all.yaml
STACK_COMPOSE = $(or $(COMPOSE_$(STACK)),$(error Unknown STACK '$(STACK)'. Choose serving, mlflow, observability, or all))
MODEL_RELEASE ?=
DVC_REMOTE ?=
MODEL_ARCHIVE = exports/$(or $(strip $(MODEL_RELEASE)),busi-batch).zip
DVC_REMOTE_OPTION = $(if $(strip $(DVC_REMOTE)),-r "$(DVC_REMOTE)")
require-model-release = $(if $(strip $(MODEL_RELEASE)),,$(error Usage: make $@ MODEL_RELEASE=<version>))
.PHONY: help install pull push download prepare add-model push-model pull-model prepare-model switch-model lint test build up down verify-dvc clean clean-preview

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
	@$(info   switch-model   Install MODEL_RELEASE and recreate the serving containers)
	@$(info   Set DVC_REMOTE=local to use the local DVC remote)
	@$(info )
	@$(info Validation:)
	@$(info   lint           Check Python and Java lint and formatting)
	@$(info   test           Run Python and Java tests. Extra pytest options via PYTEST_ARGS)
	@$(info   build          Build the Spring Boot JAR)
	@$(info )
	@$(info Docker Compose:)
	@$(info   up             Build and start the selected stack)
	@$(info   down           Stop the selected stack)
	@$(info   STACK=serving (default), mlflow, observability (includes serving), or all)
	@$(info   Example: make up STACK=all)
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
	uv sync --project frontend --locked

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
	$(RUN) python -m model_prep.prepare_model "$(MODEL_ARCHIVE)" $(if $(strip $(MODEL_RELEASE)),--expected-version "$(MODEL_RELEASE)")

switch-model: private override export MODEL_CONFIG_PATH := /app/artifacts/local-inference/serving/config.json
switch-model: private override export MODEL_PATH :=
switch-model: private override export MODEL_VERSION := $(MODEL_RELEASE)
switch-model: $(if $(strip $(MODEL_RELEASE)),prepare-model)
	$(require-model-release)
	$(SERVING_COMPOSE) up -d --build --force-recreate --wait

lint:
	$(RUN) ruff check frontend
	$(RUN) ruff format --check frontend
	$(GRADLE) checkstyleMain checkstyleTest spotlessCheck

test:
	$(RUN) pytest frontend/tests $(PYTEST_ARGS)
	$(GRADLE) test

build:
	$(GRADLE) bootJar

up:
	$(STACK_COMPOSE) up -d --build --wait

down:
	$(STACK_COMPOSE) down

verify-dvc:
	$(RUN) python frontend/tests/verify_dvc.py

clean-preview:
	uv run --project frontend --no-sync frontend/scripts/clean.py --dry-run

clean:
	uv run --project frontend --no-sync frontend/scripts/clean.py
