"""Подготовка BUSI и сохранение манифеста, разбиения и отчётов."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from .audit import audit, eligible_scans
from .split import stratify


def prepare(root, out):
    """Провести аудит, сохранить манифест, split и отчёты; вернуть статистику.

    root и out — Path. Уже сохранённый split_v2 разрешено записать повторно
    только при побайтовом совпадении, чтобы не подменить разбиение эксперимента.
    """
    frame, issues = audit(root)
    eligible = eligible_scans(frame, issues)
    split = stratify(eligible)
    (out / "splits").mkdir(parents=True, exist_ok=True)
    path = out / "splits/split_v2.csv"
    content = split.to_csv(index=False, lineterminator="\n").encode()
    # Явный перевод строки обеспечивает одинаковые байты CSV на разных ОС.
    if path.exists() and path.read_bytes() != content:
        raise ValueError(
            "Existing split_v2 differs. Use a new output directory to review the dataset revision."
        )
    path.write_bytes(content)
    # Загрузчик сверяет эту сумму перед использованием разбиения.
    digest = hashlib.sha256(content).hexdigest()
    path.with_suffix(".sha256").write_text(digest + "\n", encoding="ascii")
    frame.to_csv(out / "manifest.csv", index=False)
    # Манифест включает и снимки, исключённые из split из-за конфликта меток.
    pd.DataFrame(issues, columns=["issue", "files"]).to_csv(
        out / "audit.csv", index=False
    )
    stats = dict(
        classes=frame["class"].value_counts().to_dict(),
        issues=pd.Series([k for k, _ in issues]).value_counts().to_dict(),
        split=split.groupby(["class", "split"]).size().unstack(fill_value=0).to_dict(),
        seed=42,
        split_sha256=digest,
    )
    (out / "statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/busi"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--kaggle", action="store_true")
    args = parser.parse_args()
    if args.kaggle:
        import shutil

        import kagglehub

        source = Path(
            kagglehub.dataset_download("aryashah2k/breast-ultrasound-images-dataset")
        )
        # В архиве Kaggle каталоги классов могут находиться во вложенной папке.
        source = next(p.parent for p in source.rglob("benign") if p.is_dir())
        shutil.copytree(source, args.root)
    print(json.dumps(prepare(args.root, args.out), indent=2))
