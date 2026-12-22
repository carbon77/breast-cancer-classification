"""Prepare immutable Triton releases and atomically publish their catalog."""

import argparse
import filecmp
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import onnx

from busi_worker.heatmap import grad_cam_outputs, rollout_outputs
from busi_worker.inference import BusiPredictor
from busi_worker.prepare_model import _stage_archive


def prepare(archives, root):
    root.mkdir(parents=True, exist_ok=True)
    repository = root / "models"
    repository.mkdir(exist_ok=True)
    catalog = {}
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        for archive in archives:
            source = stage / archive.stem
            source.mkdir()
            config = source / "config.json"
            with ZipFile(archive) as bundle:
                _, model_path, manifest = _stage_archive(bundle, config, archive.stem)
            reference = BusiPredictor(config)
            name = manifest["model"]
            release = manifest["model_version"]
            if name in catalog or not re.fullmatch(r"[a-zA-Z0-9_-]+", release):
                raise ValueError(f"Invalid or duplicate release: {release}")
            graph = onnx.shape_inference.infer_shapes(onnx.load(source / model_path))
            if name == "vit_tiny":
                outputs, grid = rollout_outputs(graph, manifest["input_name"])
                heatmap = dict(method="attention-rollout", grid=grid)
            else:
                outputs, weights = grad_cam_outputs(
                    graph, manifest["output_name"], len(reference.classes)
                )
                heatmap = dict(method="grad-cam", weights=weights.tolist())
            values = {v.name: v for v in graph.graph.value_info}
            graph.graph.output.extend(values[key] for key in outputs)
            onnx.checker.check_model(graph)
            target = source / "triton"
            (target / "1").mkdir(parents=True)
            onnx.save(graph, target / "1/model.onnx")
            (target / "config.pbtxt").write_text(
                f'name: "{release}"\nbackend: "onnxruntime"\nmax_batch_size: 0\n'
                "instance_group [{ kind: KIND_CPU count: 1 }]\n",
                encoding="utf-8",
            )
            destination = repository / release
            try:
                target.rename(destination)
            except OSError:
                # Another preparation may have published this immutable release.
                if not destination.is_dir():
                    raise
                for path in ("1/model.onnx", "config.pbtxt"):
                    if not filecmp.cmp(
                        target / path, destination / path, shallow=False
                    ):
                        raise ValueError(f"Published release differs: {release}/{path}")
            catalog[name] = dict(manifest, heatmap=dict(heatmap, outputs=outputs))
        if set(catalog) != {"baseline", "resnet18", "vit_tiny"}:
            raise ValueError("Expected baseline, resnet18 and vit_tiny releases")
        index = stage / "catalog.json"
        index.write_text(json.dumps(catalog), encoding="utf-8")
        index.replace(root / "catalog.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--root", type=Path, default=Path("artifacts/triton"))
    args = parser.parse_args()
    prepare(args.archives, args.root)
