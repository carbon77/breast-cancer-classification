import ast
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pandas as pd


class BatchExportTest(TestCase):
    def test_selects_each_architecture_and_records_export_failures(self):
        notebook_path = (
            Path(__file__).resolve().parents[1] / "notebooks/03_train_batch_colab.ipynb"
        )
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        source = "".join(notebook["cells"][-1]["source"])
        code = ast.parse(source, filename=str(notebook_path))
        code.body = [node for node in code.body if isinstance(node, ast.FunctionDef)]

        def collect_result(archive, staging, base, recipe):
            return recipe, None

        def archive_candidate(downloads, staging, folder, state):
            if folder.name == "resnet-winner":
                raise ValueError("corrupt checkpoint")
            path = downloads / f"{folder.name}.zip"
            path.write_bytes(b"stub")
            return path

        namespace = dict(
            os=os,
            json=json,
            pd=pd,
            Path=Path,
            TemporaryDirectory=TemporaryDirectory,
            ZipFile=ZipFile,
            ZipInfo=ZipInfo,
            ZIP_DEFLATED=ZIP_DEFLATED,
            MODEL_DEFAULTS=("baseline", "resnet18", "vit_tiny"),
            display=lambda _: None,
            read_metadata=lambda _: None,
            read_state=lambda *_: None,
        )
        exec(compile(code, str(notebook_path), "exec"), namespace)
        namespace.update(
            collect_result=collect_result, archive_candidate=archive_candidate
        )

        cases = [
            ("resnet-winner", "resnet18", 0.9, 0.5, "completed"),
            ("baseline-lower-recall", "baseline", 0.7, 0.6, "completed"),
            ("baseline-winner", "baseline", 0.7, 0.8, "completed"),
            ("baseline-same-metrics", "baseline", 0.7, 0.8, "completed"),
            ("baseline-interrupted", "baseline", 1.0, 1.0, "interrupted"),
        ]
        recipes = [
            dict(
                id=run_id,
                model=model,
                status=status,
                validation_macro_f1=f1,
                validation_recall_malignant=recall,
                seed=42,
                epochs_completed=1,
                error=None,
            )
            for run_id, model, f1, recall, status in cases
        ]

        with TemporaryDirectory() as directory:
            report_path = namespace["export_series"](Path(directory), recipes)
            self.assertEqual(report_path.name, "busi-batch-report.zip")
            with ZipFile(report_path) as report:
                self.assertEqual(
                    set(report.namelist()),
                    {"series.json", "summary.csv", "mlflow-export.json"},
                )
                series = json.loads(report.read("series.json"))
            baseline, resnet, vit = series["selections"]
            self.assertEqual(baseline["id"], "baseline-winner")
            self.assertEqual(baseline["archive"], "baseline-winner.zip")
            self.assertEqual(baseline["size_bytes"], 4)
            self.assertEqual(resnet["status"], "export_failed")
            self.assertIn("corrupt checkpoint", resnet["error"])
            self.assertEqual(vit["status"], "no_completed_candidate")
