"""Импортировать ZIP трекинга BUSI в локальный или удалённый MLflow."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from mlflow.entities import Metric, Param, RunTag
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

SOURCE_TAG = "busi.export.source_run_id"
PROGRESS_TAG = "busi.export.progress"


def artifact_paths(archive, item, staging):
    """Копировать только перечисленные файлы и проверить их SHA-256."""
    source_id = item["source_run_id"]
    if not re.fullmatch(r"[0-9a-f]{32}", source_id):
        raise ValueError("Некорректный исходный MLflow run ID.")
    for artifact in item["artifacts"]:
        name = artifact["path"]
        relative = PurePosixPath(name)
        if (
            relative.is_absolute()
            or relative.as_posix() != name
            or not relative.parts
            or ".." in relative.parts
            or "\\" in name
            or ":" in name
        ):
            raise ValueError(f"Некорректный путь артефакта: {name}")
        target = staging.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        checksum = hashlib.sha256()
        with (
            archive.open(f"runs/{source_id}/{name}") as source,
            target.open("xb") as out,
        ):
            while chunk := source.read(1024 * 1024):
                checksum.update(chunk)
                out.write(chunk)
        if checksum.hexdigest() != artifact["sha256"]:
            raise ValueError(f"SHA-256 артефакта отличается: {name}")


def destination_run(client, item, experiment_id):
    source_id = item["source_run_id"]
    try:
        original = client.get_run(source_id)
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
    else:
        if original.info.experiment_id == experiment_id:
            return original
    matches = client.search_runs(
        [experiment_id],
        filter_string=f"tags.`{SOURCE_TAG}` = '{source_id}'",
        max_results=2,
    )
    if len(matches) > 1:
        raise ValueError(f"Найдено несколько импортов run {source_id}.")
    if matches:
        return matches[0]
    return client.create_run(
        experiment_id, run_name=item["name"], tags={SOURCE_TAG: source_id}
    )


def log_metrics(client, run_id, points):
    by_key = defaultdict(list)
    for point in points:
        by_key[point["key"]].append(point)

    pending = []
    progress = (0, 0)
    for key, values in by_key.items():
        existing = {
            point.step: point.value for point in client.get_metric_history(run_id, key)
        }
        if key == "val_macro_f1":
            progress = (max(existing, default=0), progress[1])
        if key == "test_accuracy":
            progress = (progress[0], int(0 in existing))
        for point in values:
            step, value = point["step"], point["value"]
            if step in existing:
                if existing[step] != value:
                    raise ValueError(f"Конфликт метрики {key} на шаге {step}.")
                continue
            pending.append(Metric(key, value, point["timestamp_ms"], step))
            existing[step] = value
    for offset in range(0, len(pending), 1000):
        client.log_batch(
            run_id, metrics=pending[offset : offset + 1000], synchronous=True
        )
    return progress


def import_run(archive, item, client, artifact_location):
    with TemporaryDirectory() as temp:
        staging = Path(temp)
        artifact_paths(archive, item, staging)
        name = item["experiment"]
        experiment = client.get_experiment_by_name(name)
        experiment_id = (
            experiment.experiment_id
            if experiment
            else client.create_experiment(name, artifact_location=artifact_location)
        )
        run = destination_run(client, item, experiment_id)
        run_id = run.info.run_id
        parameters = [Param(key, str(value)) for key, value in item["params"].items()]
        if any(
            param.key in run.data.params and run.data.params[param.key] != param.value
            for param in parameters
        ):
            raise ValueError(f"Параметры сохранённого run {run_id} отличаются.")
        client.log_batch(run_id, params=parameters, synchronous=True)
        live_progress = log_metrics(client, run_id, item["metrics"])
        snapshot = (item["epoch_count"], int(item["has_test"]))
        # У импортированного run метрики могли записаться до ошибки загрузки файлов.
        recorded = run.data.tags.get(PROGRESS_TAG, "0,0")
        imported_progress = tuple(map(int, recorded.split(",")))
        previous = (
            live_progress if run_id == item["source_run_id"] else imported_progress
        )
        if snapshot >= previous:
            client.log_artifacts(run_id, str(staging))
            tags = [RunTag(key, str(value)) for key, value in item["tags"].items()]
            tags.append(RunTag(PROGRESS_TAG, f"{snapshot[0]},{snapshot[1]}"))
            client.log_batch(run_id, tags=tags, synchronous=True)
        if run_id != item["source_run_id"] and run.info.status != "FINISHED":
            client.set_terminated(run_id)
        return run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="ZIP, скачанный из ноутбука")
    parser.add_argument("--tracking-uri", help="URI существующего MLflow")
    parser.add_argument(
        "--store",
        type=Path,
        default=Path("artifacts/imported-mlflow"),
        help="Каталог локального MLflow по умолчанию",
    )
    args = parser.parse_args()
    tracking_uri, artifact_location = args.tracking_uri, None
    if not tracking_uri:
        store = args.store.resolve()
        store.mkdir(parents=True, exist_ok=True)
        tracking_uri = f"sqlite:///{(store / 'mlflow.db').as_posix()}"
        artifact_location = (store / "artifacts").as_uri()
    client = MlflowClient(tracking_uri=tracking_uri)

    with ZipFile(args.archive) as archive:
        manifest = json.loads(archive.read("mlflow-export.json"))
        if manifest["schema_version"] != 1 or not manifest["runs"]:
            raise ValueError("Неподдерживаемый формат экспорта BUSI.")
        for item in manifest["runs"]:
            run_id = import_run(archive, item, client, artifact_location)
            print(f"{item['name']}: {item['source_run_id']} → {run_id}")
    print(f"MLflow: {tracking_uri}")


if __name__ == "__main__":
    main()
