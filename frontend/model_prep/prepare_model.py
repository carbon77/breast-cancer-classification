"""Подготовка файлов инференса из версионированного ZIP-архива BUSI."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import numpy as np
import onnxruntime as ort

from busi import CLASSES
from model_prep.heatmap import stage_heatmap

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2]
    / "artifacts/local-inference/serving/config.json"
)


def relative_path(value: str) -> PurePosixPath:
    """Проверить, что путь относительный и остаётся внутри архива."""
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
        staged_config = staging_dir / "config.json"
        manifest_path, model_path, manifest = _stage_archive(
            archive, staged_config, expected_version
        )
        model_bytes = (staging_dir / model_path).read_bytes()
        probe = _validate_model(manifest, model_bytes)
        heatmap_path = stage_heatmap(
            staging_dir, serving_dir, manifest, model_bytes, probe
        )
        config = json.loads(staged_config.read_bytes())
        config.pop("heatmap_path", None)
        if heatmap_path is not None:
            _publish_heatmap(staging_dir, serving_dir, heatmap_path)
            config["heatmap_path"] = heatmap_path.as_posix()
        staged_config.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        _publish_version(staging_dir, serving_dir, manifest_path, model_path, manifest)
        staged_config.replace(config_path)


def _stage_archive(
    archive: ZipFile, staged_config: Path, expected_version: str | None
) -> tuple[PurePosixPath, PurePosixPath, dict]:
    """Проверить метаданные ZIP и извлечь конфигурацию, манифест и ONNX."""
    config_bytes = archive.read("serving/config.json")
    config = json.loads(config_bytes)
    if expected_version is not None and config["model_version"] != expected_version:
        raise ValueError(
            f"Ожидалась версия {expected_version!r}, в архиве {config['model_version']!r}."
        )

    manifest_path = relative_path(config["manifest_path"])
    model_version = config["model_version"]
    if len(manifest_path.parts) < 3 or manifest_path.parts[:2] != (
        "models",
        model_version,
    ):
        raise ValueError("Манифест должен находиться в каталоге версии модели.")

    manifest_bytes = archive.read(f"serving/{manifest_path}")
    manifest = json.loads(manifest_bytes)
    if manifest["schema_version"] != 1 or manifest["model_version"] != model_version:
        raise ValueError("Несовместимый манифест модели BUSI.")

    model_path = manifest_path.parent / relative_path(manifest["model_path"])
    if model_path == manifest_path:
        raise ValueError("Файлы ONNX и манифеста должны различаться.")

    staging_dir = staged_config.parent
    staged_model = staging_dir / model_path
    staged_model.parent.mkdir(parents=True)
    with (
        archive.open(f"serving/{model_path}") as source,
        staged_model.open("wb") as destination,
    ):
        copyfileobj(source, destination)
    (staging_dir / manifest_path).write_bytes(manifest_bytes)
    staged_config.write_bytes(config_bytes)
    return manifest_path, model_path, manifest


def _validate_model(manifest: dict, model: bytes) -> np.ndarray:
    if hashlib.sha256(model).hexdigest() != manifest["model_sha256"]:
        raise ValueError("SHA-256 файла ONNX отличается от манифеста.")
    preprocessing = manifest["preprocessing"]
    size = preprocessing["size"]
    mean = np.asarray(preprocessing["mean"], dtype=np.float32)
    std = np.asarray(preprocessing["std"], dtype=np.float32)
    if (
        preprocessing["channels"] != "RGB"
        or preprocessing["interpolation"] != "bilinear"
        or tuple(preprocessing["classes"]) != CLASSES
        or len(size) != 2
        or any(type(side) is not int or side < 1 for side in size)
        or mean.shape != (3,)
        or std.shape != (3,)
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or (std <= 0).any()
    ):
        raise ValueError("Некорректные параметры preprocessing модели BUSI.")

    probe = np.empty((1, 3, *size), dtype=np.float32)
    probe[:] = (-mean / std)[:, None, None]
    try:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(
            model, sess_options=options, providers=["CPUExecutionProvider"]
        )
        (logits,) = session.run(
            [manifest["output_name"]], {manifest["input_name"]: probe}
        )
        if logits.shape != (1, len(CLASSES)) or not np.isfinite(logits).all():
            raise ValueError(
                "Выход ONNX должен содержать конечные логиты для каждого класса."
            )
    except Exception as error:
        raise ValueError(f"Ошибка пробного CPU-инференса BUSI: {error}") from error
    return probe


def _publish_heatmap(
    staging_dir: Path, serving_dir: Path, metadata: PurePosixPath
) -> None:
    staged = staging_dir / metadata.parent
    if not staged.exists():
        return
    published = serving_dir / metadata.parent
    published.parent.mkdir(parents=True, exist_ok=True)
    try:
        staged.rename(published)
    except OSError:
        if not published.is_dir() or any(
            (published / file.name).read_bytes() != file.read_bytes()
            for file in staged.iterdir()
        ):
            raise


def _publish_version(
    staging_dir: Path,
    serving_dir: Path,
    manifest_path: PurePosixPath,
    model_path: PurePosixPath,
    manifest: dict,
) -> None:
    """Опубликовать каталог версии или подтвердить совпадение существующих файлов."""
    version_dir = PurePosixPath(*manifest_path.parts[:2])
    published_version = serving_dir / version_dir
    published_version.parent.mkdir(exist_ok=True)
    try:
        # Параллельная публикация той же версии оставит первый полный каталог.
        (staging_dir / version_dir).rename(published_version)
        return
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
            f"Версия {manifest['model_version']!r} уже опубликована с другими файлами."
        ) from None


def main() -> None:
    """Разобрать параметры CLI и подготовить модель из указанного архива."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--expected-version")
    args = parser.parse_args()
    try:
        prepare_model(
            args.archive, args.config_path, expected_version=args.expected_version
        )
    except (
        BadZipFile,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as error:
        parser.error(f"Не удалось подготовить модель: {error}")


if __name__ == "__main__":
    main()
