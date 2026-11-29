import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from serving.prepare_model import prepare_model


def write_archive(path: Path, version: str, *, include_model: bool = True) -> bytes:
    model = f"mock ONNX model {version}".encode()
    model_dir = f"models/{version}"
    config = {"model_version": version, "manifest_path": f"{model_dir}/manifest.json"}
    manifest = {
        "schema_version": 1,
        "model_version": version,
        "model_path": "model.onnx",
        "model_sha256": hashlib.sha256(model).hexdigest(),
    }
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
