"""Arma las carpetas que se suben a Vercel, una por proyecto.

    python scripts/preparar_vercel.py --base ../IdeoGraphCO-BE/data/ideographco.db \\
        --modelo models/beto-cribado-s42-onnx

- build/vercel/api → proyecto ideographco-api: src/ + la base reducida
  (scripts/base_demo.py, verificada contra la original) + api/index.py.
- build/vercel/modelo → proyecto ideographco-modelo: inference/ sin lo que
  importa PyTorch + src/core/schema.py + el artefacto ONNX + api/index.py.

`--solo api` o `--solo modelo` arma una sola. Cada carpeta conserva su
.vercel/ (el enlace con el proyecto) entre corridas. Después:

    npx vercel@latest deploy --prod --cwd build/vercel/api

Pasos completos y variables de cada proyecto: deploy/vercel/README.md.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.base_demo import api_snapshot, build_demo_db  # noqa: E402

TEMPLATES = ROOT / "deploy" / "vercel"
BUILD = ROOT / "build" / "vercel"
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")
# Archivos de inference/ que importan PyTorch: no van en la función del modelo.
TORCH_ONLY = {"predictor.py", "export_checkpoint.py", "export_onnx.py", "requirements.txt"}
# Vercel rechaza al subir cualquier archivo de más de 100 MB (plan Hobby).
MAX_UPLOAD_BYTES = 100_000_000


def reset(folder: Path) -> None:
    """Vacía la carpeta, menos .vercel/ (el enlace con el proyecto)."""
    folder.mkdir(parents=True, exist_ok=True)
    for child in folder.iterdir():
        if child.name == ".vercel":
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def common_files(folder: Path, index: str, requirements: str) -> None:
    # Sin framework, Vercel sirve como estático todo lo que no es función: los pesos del modelo y la
    # base quedarían descargables. vercel.json limita lo estático a public/, que solo lleva robots.txt.
    (folder / "public").mkdir()
    shutil.copyfile(TEMPLATES / "robots.txt", folder / "public" / "robots.txt")
    (folder / "api").mkdir()
    shutil.copyfile(TEMPLATES / index, folder / "api" / "index.py")
    shutil.copyfile(TEMPLATES / requirements, folder / "requirements.txt")
    shutil.copyfile(TEMPLATES / "vercel.json", folder / "vercel.json")
    shutil.copyfile(TEMPLATES / "python-version", folder / ".python-version")
    shutil.copyfile(TEMPLATES / "vercelignore", folder / ".vercelignore")


def folder_size_mb(folder: Path) -> float:
    files = (p for p in folder.rglob("*") if p.is_file() and ".vercel" not in p.parts)
    return sum(p.stat().st_size for p in files) / 1e6


def build_api(base: Path) -> Path:
    folder = BUILD / "api"
    reset(folder)
    shutil.copytree(ROOT / "src", folder / "src", ignore=IGNORE)
    common_files(folder, "api_index.py", "requirements-api.txt")
    demo = folder / "data" / "demo.db"
    counts = build_demo_db(base, demo)
    if counts["con_texto"]:
        sys.exit("La base reducida quedó con textos completos")
    original, reduced = api_snapshot(base), api_snapshot(demo)
    if original != reduced:
        sys.exit("La API responde distinto con la base reducida: revisa scripts/base_demo.py")
    print(f"{folder}: {folder_size_mb(folder):.1f} MB; base {counts}; "
          f"{len(original)} respuestas de la API idénticas a la base original")
    return folder


def build_modelo(modelo: Path) -> Path:
    meta = json.loads((modelo / "ideographco.json").read_text(encoding="utf-8"))
    parity = (meta.get("onnx") or {}).get("parity")
    if not parity:
        sys.exit(f"{modelo} no es un artefacto ONNX verificado (python -m inference.export_onnx)")
    # Los artefactos anteriores a los pesos de 8 bits no traen `passed`: todos los
    # textos debían conservar la clase y las probabilidades.
    passed = parity.get("passed")
    if passed is None:
        passed = (
            parity["same_label"] == parity["texts"] and parity["max_abs_diff"] <= parity["tolerance"]
        )
    if not passed:
        sys.exit(f"{modelo} no pasó la paridad con PyTorch: {parity}")

    folder = BUILD / "modelo"
    reset(folder)
    shutil.copytree(
        ROOT / "inference",
        folder / "inference",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", *TORCH_ONLY),
    )
    (folder / "src" / "core").mkdir(parents=True)
    for name in ("src/__init__.py", "src/core/__init__.py", "src/core/schema.py"):
        shutil.copyfile(ROOT / name, folder / name)
    (folder / "modelo").mkdir()
    for name in [*meta["onnx"]["files"], "tokenizer.json", "ideographco.json"]:
        if (modelo / name).stat().st_size > MAX_UPLOAD_BYTES:
            sys.exit(f"{modelo / name} pasa de 100 MB: Vercel no lo acepta (reexporta con inference.export_onnx)")
        shutil.copyfile(modelo / name, folder / "modelo" / name)
    common_files(folder, "modelo_index.py", "requirements-modelo.txt")
    print(f"{folder}: {folder_size_mb(folder):.0f} MB; modelo {meta['model_version']} "
          f"(paridad: {parity['same_label']}/{parity['texts']} misma clase, "
          f"dif. máx. {parity['max_abs_diff']:.1e})")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", type=Path, help="Base SQLite completa (data/ideographco.db)")
    parser.add_argument("--modelo", type=Path, help="Artefacto ONNX (inference/export_onnx.py)")
    parser.add_argument("--solo", choices=("api", "modelo"))
    args = parser.parse_args()

    if args.solo != "modelo":
        if not args.base:
            parser.error("--base es obligatoria para armar la API")
        build_api(args.base)
    if args.solo != "api":
        if not args.modelo:
            parser.error("--modelo es obligatoria para armar el modelo")
        build_modelo(args.modelo)


if __name__ == "__main__":
    main()
