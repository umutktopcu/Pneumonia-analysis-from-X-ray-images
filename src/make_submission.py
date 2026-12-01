"""Build the course submission zip (report, code, results, final model) in the project root.

Included: report PDF, BENIOKU.md, DECISIONS.md, requirements.txt, src/*.py, outputs/ (without *.zip),
checkpoints/efficientnet_b0_ft.pt (final model, D15). Excluded: raw data, caches, other checkpoints, git files.

Usage (project root): python src/make_submission.py
"""
import zipfile
from pathlib import Path

ROOT = Path(".")
NAME = "MTH416_Pnomoni_Siniflandirma_Proje"
FILES = ["MTH416_Pnomoni_Raporu.pdf", "BENIOKU.md", "DECISIONS.md", "requirements.txt",
         "checkpoints/efficientnet_b0_ft.pt"]


def members() -> list:
    paths = [ROOT / f for f in FILES]
    paths += sorted((ROOT / "src").glob("*.py"))
    paths += sorted(p for p in (ROOT / "outputs").rglob("*")
                    if p.is_file() and p.suffix != ".zip" and not p.name.startswith("."))
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing: {missing}")
    return paths


def main() -> None:
    out = ROOT / f"{NAME}.zip"
    paths = members()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, Path(NAME) / p)
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        names = z.namelist()
    print(f"{out}: {len(names)} files, {out.stat().st_size / 1e6:.1f} MB")
    print("has predict demo outputs:", any("/outputs/predict/" in n for n in names))


if __name__ == "__main__":
    main()
