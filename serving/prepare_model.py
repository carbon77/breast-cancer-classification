"""Подготовка файлов инференса из версионированного ZIP-архива BUSI."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from serving.inference import BusiPredictor

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "artifacts/local-inference/serving/config.json"
)


def relative_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in value
        or ":" in value
    ):
        raise ValueError(f"Ожидается относительный путь в архиве: {value!r}")
    return path


def prepare_model(
    archive_path: Path,
    config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    expected_version: str | None = None,
) -> None:
    """Проверить новую версию, опубликовать её каталог и переключить конфигурацию."""
    serving_dir = config_path.parent
    serving_dir.mkdir(parents=True, exist_ok=True)

    with (
        ZipFile(archive_path) as archive,
        TemporaryDirectory(prefix=".prepare-model-", dir=serving_dir) as temporary_dir,
    ):
        staging_dir = Path(temporary_dir)
        config_bytes = archive.read("serving/config.json")
        config = json.loads(config_bytes)
        if expected_version is not None and config["model_version"] != expected_version:
            raise ValueError(
                f"Ожидалась версия {expected_version!r}, в архиве {config['model_version']!r}."
            )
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
        staged_manifest = staging_dir / manifest_path
        staged_manifest.write_bytes(manifest_bytes)
        staged_config = staging_dir / "config.json"
        staged_config.write_bytes(config_bytes)
        BusiPredictor(staged_config)

        version_dir = PurePosixPath(*manifest_path.parts[:2])
        published_version = serving_dir / version_dir
        published_version.parent.mkdir(exist_ok=True)
        try:
            # Параллельная публикация той же версии оставит первый полный каталог.
            (staging_dir / version_dir).rename(published_version)
        except OSError:
            if not published_version.is_dir():
                raise
            try:
                existing_manifest = json.loads(
                    (serving_dir / manifest_path).read_text(encoding="utf-8")
                )
                with (serving_dir / model_path).open("rb") as stream:
                    same_bundle = (
                        existing_manifest == manifest
                        and hashlib.file_digest(stream, "sha256").hexdigest()
                        == manifest["model_sha256"]
                    )
            except (OSError, ValueError):
                same_bundle = False
            if not same_bundle:
                raise ValueError(
                    f"Версия {config['model_version']!r} уже опубликована с другими файлами."
                ) from None
        staged_config.replace(config_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--expected-version")
    args = parser.parse_args()
    try:
        prepare_model(
            args.archive, args.config_path, expected_version=args.expected_version
        )
    except (BadZipFile, KeyError, OSError, TypeError, ValueError) as error:
        parser.error(f"Не удалось подготовить модель: {error}")


if __name__ == "__main__":
    main()
