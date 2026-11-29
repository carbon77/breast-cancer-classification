"""Подготовка файлов инференса из версионированного ZIP-архива BUSI."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "artifacts/local-inference/serving/config.json"
)


def relative_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError(f"Ожидается относительный путь в архиве: {value!r}")
    return path


def prepare_model(archive_path: Path, config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Распаковать файлы модели и опубликовать её конфигурацию последней."""
    serving_dir = config_path.parent
    staging_parent = serving_dir.parent
    staging_parent.mkdir(parents=True, exist_ok=True)

    with (
        ZipFile(archive_path) as archive,
        TemporaryDirectory(
            prefix="prepare-model-", dir=staging_parent
        ) as temporary_dir,
    ):
        staging_dir = Path(temporary_dir)
        config_bytes = archive.read("serving/config.json")
        config = json.loads(config_bytes)
        manifest_path = relative_path(config["manifest_path"])
        if manifest_path.parts[:2] != ("models", config["model_version"]) or (
            len(manifest_path.parts) < 3
        ):
            raise ValueError("Манифест должен находиться в каталоге версии модели.")

        manifest_bytes = archive.read(f"serving/{manifest_path}")
        manifest = json.loads(manifest_bytes)
        if (
            manifest["schema_version"] != 1
            or manifest["model_version"] != config["model_version"]
        ):
            raise ValueError("Несовместимый манифест модели BUSI.")

        model_path = manifest_path.parent / relative_path(manifest["model_path"])
        if model_path == manifest_path:
            raise ValueError("Файлы ONNX и манифеста должны различаться.")

        staged_model = staging_dir / model_path
        staged_model.parent.mkdir(parents=True)
        with (
            archive.open(f"serving/{model_path}") as source,
            staged_model.open("wb") as destination,
        ):
            copyfileobj(source, destination)
        with staged_model.open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != manifest["model_sha256"]
            ):
                raise ValueError("SHA-256 файла ONNX отличается от манифеста.")

        staged_manifest = staging_dir / manifest_path
        staged_manifest.write_bytes(manifest_bytes)
        staged_config = staging_dir / "config.json"
        staged_config.write_bytes(config_bytes)

        model_destination = serving_dir / model_path
        model_destination.parent.mkdir(parents=True, exist_ok=True)
        (serving_dir / manifest_path).parent.mkdir(parents=True, exist_ok=True)
        staged_model.replace(model_destination)
        staged_manifest.replace(serving_dir / manifest_path)
        staged_config.replace(config_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        prepare_model(args.archive)
    except (BadZipFile, KeyError, OSError, TypeError, ValueError) as error:
        parser.error(f"Не удалось подготовить модель: {error}")


if __name__ == "__main__":
    main()
