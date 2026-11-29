"""Запустить ячейки эксперимента BUSI из командной строки."""

import argparse
import json
from pathlib import Path

SMOKE_RESULTS = Path(__file__).resolve().parents[1] / "artifacts/training-smoke"


def run_experiment(overrides: list[str], *, smoke_split_sha256: str | None = None):

    notebook = (
        Path(__file__).resolve().parents[1] / "notebooks" / "02_train_colab.ipynb"
    )
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    sources = {
        cell["id"]: "".join(cell["source"])
        for cell in cells
        if cell["cell_type"] == "code"
        and "colab-only" not in cell["metadata"].get("tags", [])
    }
    namespace = {
        "__name__": "__main__",
        "CLI_OVERRIDES": overrides,
        "CLI_CELL_SOURCES": sources,
    }
    for cell_id, source in sources.items():
        if cell_id == "cell-04":
            if smoke_split_sha256 is not None:
                # Use the same notebook check with the expected synthetic split digest.
                namespace["SPLIT_SHA256"] = smoke_split_sha256
            elif namespace["base"].is_relative_to(SMOKE_RESULTS.resolve()):
                raise ValueError(
                    "Каталог синтетического запуска зарезервирован для --smoke."
                )
        exec(compile(source, f"{notebook}#{cell_id}", "exec"), namespace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "overrides", nargs="*", metavar="KEY=VALUE", help="Hydra overrides"
    )
    run_experiment(parser.parse_args().overrides)


if __name__ == "__main__":
    main()
