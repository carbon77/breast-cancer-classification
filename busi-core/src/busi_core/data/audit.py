"""Аудит PNG, масок и точных дубликатов."""

import hashlib
import json
import re

import pandas as pd
from PIL import Image

from busi_core import CLASSES

# У одного снимка может быть несколько масок: name_mask.png, name_mask_1.png и т. д.
MASK = re.compile(r"(.+)_mask(?:_\d+)?$", re.I)


def audit(root):
    """Вернуть манифест читаемых снимков и список проблем с файлами и масками.

    root — Path с каталогами классов. Маски связываются со снимками по имени
    внутри класса; сами маски в строки манифеста не попадают.
    """
    rows, issues = [], []
    for label in CLASSES:
        folder = root / label
        if not folder.is_dir():
            raise ValueError(f"Missing class directory: {folder}")
        scans, masks = {}, {}
        for path in sorted(folder.iterdir()):
            rel = path.relative_to(root).as_posix()
            if not path.is_file() or path.suffix.lower() != ".png":
                issues.append(("unexpected_entry", rel))
                continue
            match = MASK.fullmatch(path.stem)
            try:
                with Image.open(path) as im:
                    if im.format != "PNG":
                        raise ValueError("format")
                    im.verify()
                # После verify() файл нужно открыть заново для загрузки пикселей.
                with Image.open(path) as im:
                    im.load()
                    if match:
                        masks.setdefault(match[1], []).append((rel, im.size))
                        continue
                    scans[path.stem] = dict(
                        filepath=rel,
                        width=im.width,
                        height=im.height,
                        channels=len(im.getbands()),
                        mode=im.mode,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    )
            except (OSError, ValueError, SyntaxError):
                issues.append(("invalid_png", rel))
        for name, scan in scans.items():
            # pop убирает сопоставленные маски; оставшиеся ниже считаются сиротами.
            associated = masks.pop(name, [])
            if not associated:
                issues.append(("missing_mask", scan["filepath"]))
            for rel, size in associated:
                if size != (scan["width"], scan["height"]):
                    issues.append(("mask_size_mismatch", rel))
            rows.append(
                {
                    **scan,
                    "class": label,
                    "masks": json.dumps([p for p, _ in associated]),
                }
            )
        for items in masks.values():
            issues.extend(("orphan_mask", p) for p, _ in items)
    return pd.DataFrame(rows), issues


def eligible_scans(frame, issues):
    """Оставить одну копию файла; одинаковые файлы с разными метками исключить."""
    duplicates = frame[frame.sha256.duplicated(keep=False)]
    excluded = []
    for _, copies in duplicates.groupby("sha256"):
        paths = copies.filepath.tolist()
        issues.append(("exact_duplicate", " | ".join(paths)))
        if copies["class"].nunique() > 1:
            issues.extend(("conflicting_labels", path) for path in paths)
            excluded.extend(paths)
        else:
            excluded.extend(paths[1:])
    return frame[~frame.filepath.isin(excluded)]
