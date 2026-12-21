import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from model_prep.prepare_model import prepare_model
from tests.fixture_model import FIXTURE_CONFIG, grad_cam_config


def write_archive(
    path: Path,
    version: str,
    *,
    include_model: bool = True,
    model: bytes | None = None,
    manifest_updates: dict | None = None,
) -> bytes:
    fixture_config = json.loads(FIXTURE_CONFIG.read_text(encoding="utf-8"))
    fixture_manifest_path = FIXTURE_CONFIG.parent / fixture_config["manifest_path"]
    manifest = json.loads(fixture_manifest_path.read_text(encoding="utf-8"))
    if model is None:
        model = (fixture_manifest_path.parent / manifest["model_path"]).read_bytes()
    model_dir = f"models/{version}"
    config = {"model_version": version, "manifest_path": f"{model_dir}/manifest.json"}
    manifest.update(
        model_version=version, model_sha256=hashlib.sha256(model).hexdigest()
    )
    manifest.update(manifest_updates or {})
    with ZipFile(path, "w") as archive:
        archive.writestr("serving/config.json", json.dumps(config))
        archive.writestr(f"serving/{model_dir}/manifest.json", json.dumps(manifest))
        if include_model:
            archive.writestr(f"serving/{model_dir}/model.onnx", model)
        archive.writestr("summary.csv", "model,score\n")
    return model


class PrepareModelTest(unittest.TestCase):
    def test_extracts_only_serving_files_on_repeated_runs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "local-inference/serving/config.json"
            archive = root / "busi-batch.zip"
            model = write_archive(archive, "baseline")

            for _ in range(2):
                prepare_model(archive, config_path)
                files = {
                    path.relative_to(config_path.parent.parent).as_posix()
                    for path in config_path.parent.parent.rglob("*")
                    if path.is_file()
                }
                self.assertEqual(
                    files,
                    {
                        "serving/config.json",
                        "serving/models/baseline/manifest.json",
                        "serving/models/baseline/model.onnx",
                    },
                )
                self.assertEqual(
                    (config_path.parent / "models/baseline/model.onnx").read_bytes(),
                    model,
                )

    def test_incomplete_archive_preserves_existing_model(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "local-inference/serving/config.json"
            archive = root / "busi-batch.zip"
            model = write_archive(archive, "baseline")
            prepare_model(archive, config_path)
            previous_config = config_path.read_bytes()

            write_archive(archive, "new-version", include_model=False)
            with self.assertRaisesRegex(KeyError, "model.onnx"):
                prepare_model(archive, config_path)

            self.assertEqual(config_path.read_bytes(), previous_config)
            self.assertEqual(
                (config_path.parent / "models/baseline/model.onnx").read_bytes(), model
            )
            self.assertFalse((config_path.parent / "models/new-version").exists())

    def test_unexpected_release_preserves_existing_model(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "serving/config.json"
            archive = root / "release.zip"
            write_archive(archive, "baseline")
            prepare_model(archive, config_path, expected_version="baseline")
            previous_config = config_path.read_bytes()

            write_archive(archive, "other-release")
            with self.assertRaisesRegex(ValueError, "expected-release.*other-release"):
                prepare_model(archive, config_path, expected_version="expected-release")

            self.assertEqual(config_path.read_bytes(), previous_config)
            self.assertFalse((config_path.parent / "models/other-release").exists())

    def test_bad_onnx_does_not_replace_active_config(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "model.zip"
            config_path = root / "serving/config.json"
            write_archive(archive, "baseline")
            prepare_model(archive, config_path)
            previous_config = config_path.read_bytes()

            for archive_options, error in (
                ({"model": b"not ONNX"}, "Ошибка пробного CPU-инференса"),
                ({"manifest_updates": {"model_sha256": "wrong-sha"}}, "SHA-256"),
                (
                    {"manifest_updates": {"model_version": "wrong"}},
                    "Несовместимый манифест",
                ),
            ):
                with self.subTest(error=error):
                    write_archive(archive, "broken", **archive_options)
                    with self.assertRaisesRegex(ValueError, error):
                        prepare_model(archive, config_path)
                    self.assertEqual(config_path.read_bytes(), previous_config)
                    self.assertFalse((config_path.parent / "models/broken").exists())

    def test_switch_and_rollback_preserve_version_directories(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "serving/custom.json"
            baseline = root / "baseline.zip"
            candidate = root / "candidate.zip"
            write_archive(baseline, "baseline")
            prepare_model(baseline, config_path)
            original_config = config_path.read_bytes()
            write_archive(candidate, "candidate")
            prepare_model(candidate, config_path)
            self.assertEqual(
                json.loads(config_path.read_bytes())["model_version"], "candidate"
            )
            new_config = config_path.read_bytes()
            baseline_manifest = config_path.parent / "models/baseline/manifest.json"
            original_manifest = baseline_manifest.read_bytes()

            conflicting = root / "conflicting.zip"
            write_archive(
                conflicting, "baseline", manifest_updates={"model": "changed"}
            )
            with self.assertRaisesRegex(ValueError, "уже опубликована"):
                prepare_model(conflicting, config_path)
            self.assertEqual(baseline_manifest.read_bytes(), original_manifest)
            self.assertEqual(config_path.read_bytes(), new_config)

            prepare_model(baseline, config_path)
            self.assertEqual(config_path.read_bytes(), original_config)
            self.assertEqual(
                json.loads(config_path.read_bytes())["model_version"], "baseline"
            )
            self.assertTrue(
                (config_path.parent / "models/candidate/manifest.json").is_file()
            )

    def test_prepares_heatmap_for_an_already_installed_release(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            grad_cam_config(source)
            archive = root / "grad-cam.zip"
            config = root / "serving/config.json"
            model = (source / "model.onnx").read_bytes()
            write_archive(
                archive, "grad-cam", model=model, manifest_updates={"model": "baseline"}
            )

            existing = config.parent / "models/grad-cam"
            existing.mkdir(parents=True)
            with ZipFile(archive) as zipped:
                for name in ("manifest.json", "model.onnx"):
                    (existing / name).write_bytes(
                        zipped.read(f"serving/models/grad-cam/{name}")
                    )

            prepare_model(archive, config)
            first = config.read_bytes()
            metadata_path = config.parent / json.loads(first)["heatmap_path"]
            metadata = json.loads(metadata_path.read_bytes())
            self.assertEqual(metadata["method"], "grad-cam")
            self.assertEqual(metadata["outputs"], ["features"])
            self.assertEqual(
                metadata["source_sha256"], hashlib.sha256(model).hexdigest()
            )
            self.assertEqual((existing / "model.onnx").read_bytes(), model)

            prepare_model(archive, config)
            self.assertEqual(config.read_bytes(), first)

            (metadata_path.parent / "model.onnx").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "не прошли проверку"):
                prepare_model(archive, config)
            self.assertEqual(config.read_bytes(), first)
