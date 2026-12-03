"""Package the final source, documentation and model from the working directory."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
GROUP = "PL1-G08"


def build_zip(output: Path, javadoc: Path, jar: Path) -> None:
    files = {
        "relatorio.pdf": ROOT / "report/relatorio.pdf",
        "perceptron.jar": jar,
    }
    for name in (
        "README.md",
        "Makefile",
        ".editorconfig",
        ".gitignore",
        ".github/workflows/ci.yml",
        "data/dataset.csv",
        "data/labels.csv",
        "docs/Problem4-Perceptron-1.pdf",
        "models/model-shape.properties",
        "report/generate_report.py",
        "reports/shape-history.csv",
        "reports/shape-runs.csv",
        "reports/experiments/shape.csv",
    ):
        files[name] = ROOT / name
    javadoc.joinpath("index.html").stat()
    for directory, prefix in (
        (ROOT / "src", "src"),
        (ROOT / "config", "config"),
        (ROOT / "scripts", "scripts"),
        (ROOT / "docs/provided", "docs/provided"),
        (javadoc, "javadoc"),
    ):
        for path in directory.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                files[f"{prefix}/{path.relative_to(directory).as_posix()}"] = path

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".zip", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            for name, path in sorted(files.items()):
                archive.write(path, f"{GROUP}/{name}")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--javadoc", type=Path, default=ROOT / "build/javadoc")
    parser.add_argument("--jar", type=Path, default=ROOT / "build/perceptron.jar")
    parser.add_argument("--output", type=Path, default=ROOT / f"{GROUP}-Problem4.zip")
    args = parser.parse_args()
    build_zip(args.output, args.javadoc, args.jar)
    print(f"Created {args.output}")
