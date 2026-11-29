"""Запустить ячейки эксперимента BUSI из командной строки."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "overrides", nargs="*", metavar="KEY=VALUE", help="Hydra overrides"
    )
    args = parser.parse_args()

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
        "CLI_OVERRIDES": args.overrides,
        "CLI_CELL_SOURCES": sources,
    }
    for cell_id, source in sources.items():
        exec(compile(source, f"{notebook}#{cell_id}", "exec"), namespace)


if __name__ == "__main__":
    main()
