.DEFAULT_GOAL := help
RUN := uv run --locked
TRAIN_ENV ?= .venv-training
TRAIN_RUN := UV_PROJECT_ENVIRONMENT="$(TRAIN_ENV)" $(RUN) --no-dev --group training
SERVING_COMPOSE := docker compose -p busi-serving -f compose.serving.yaml
.PHONY: help install pull push download prepare prepare-model lint test train evaluate up down verify-dvc clean clean-preview

help:
	@$(info Usage: make [target])
	@$(info )
	@$(info Setup and data:)
	@$(info   install        Install project dependencies from uv.lock)
	@$(info   pull           Restore the BUSI dataset from DVC (Yandex Object Storage, S3))
	@$(info   push           Upload the BUSI dataset to DVC (Yandex Object Storage, S3))
	@$(info   download       Download BUSI from Kaggle and prepare the dataset)
	@$(info   prepare        Prepare the local BUSI dataset and generated artifacts)
	@$(info   prepare-model  Restore and unpack the ONNX serving artifact)
	@$(info )
	@$(info Validation:)
	@$(info   lint           Check Python lint and formatting)
	@$(info   test           Run pytest. Extra options via PYTEST_ARGS)
	@$(info )
	@$(info Training and API:)
	@$(info   train          Train on CPU. Use ARGS=--smoke for a small synthetic run)
	@$(info   evaluate       Evaluate the best checkpoint. Use the same ARGS)
	@$(info   up             Build and start the API with a prepared model)
	@$(info   down           Stop the API stack)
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

prepare-model:
	$(RUN) dvc pull exports/busi-batch.zip.dvc
	$(RUN) python -m serving.prepare_model exports/busi-batch.zip

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .

test:
	$(RUN) pytest $(PYTEST_ARGS)

train:
	$(TRAIN_RUN) python -m modeling.train $(ARGS)

evaluate:
	$(TRAIN_RUN) python -m modeling.evaluate $(ARGS)

up:
	$(SERVING_COMPOSE) up -d --build --wait

down:
	$(SERVING_COMPOSE) down

verify-dvc:
	$(RUN) python -m tests.verify_dvc

clean-preview:
	uv run --no-sync scripts/clean.py --dry-run

clean:
	uv run --no-sync scripts/clean.py
