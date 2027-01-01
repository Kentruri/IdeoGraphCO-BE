"""Base reducida del despliegue público: sin textos completos y la misma API."""

import json
import os
import sqlite3
from pathlib import Path

import pytest

from scripts import preparar_vercel
from scripts.base_demo import api_snapshot, build_demo_db
from scripts.preparar_vercel import TEMPLATES, build_modelo, common_files, reset
from src.db.models import SkippedUrl
from tests.conftest import make_story


def _test_db_path() -> Path:
    return Path(os.environ["DATABASE_URL"].removeprefix("sqlite:///"))


def test_demo_db_drops_full_texts_and_keeps_the_api(db_session, tmp_path):
    for index in range(3):
        make_story(db_session, index, extra_sources=1, synthesized=index == 0)
    story = make_story(db_session, 9)
    story.articles[0].explanation_support = {"populismo": "bajo"}
    db_session.add(SkippedUrl(url="https://example.com/descartada", reason="not_political"))
    db_session.commit()

    demo = tmp_path / "demo.db"
    counts = build_demo_db(_test_db_path(), demo)

    assert counts == {"stories": 4, "publicadas": 4, "articles": 7, "con_texto": 0}
    rows = sqlite3.connect(demo).execute(
        "SELECT text, explanation_support FROM articles"
    ).fetchall()
    assert rows and all(text == "" and support is None for text, support in rows)
    assert sqlite3.connect(demo).execute("SELECT count(*) FROM skipped_urls").fetchone() == (0,)
    assert api_snapshot(demo) == api_snapshot(_test_db_path())


def test_reset_keeps_the_vercel_link(tmp_path):
    (tmp_path / ".vercel").mkdir()
    (tmp_path / ".vercel" / "project.json").write_text("{}")
    (tmp_path / "src").mkdir()
    (tmp_path / "vieja.txt").write_text("x")
    reset(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == [".vercel"]


def test_model_folder_needs_a_verified_onnx_artifact(tmp_path):
    meta = {"model_version": "beto-prueba", "onnx": {"cls_id": 4}}
    (tmp_path / "ideographco.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="no es un artefacto ONNX verificado"):
        build_modelo(tmp_path)

    meta["onnx"]["parity"] = {"texts": 3, "same_label": 2, "max_abs_diff": 0.0, "tolerance": 1e-4}
    (tmp_path / "ideographco.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="no pasó la paridad"):
        build_modelo(tmp_path)


@pytest.mark.parametrize("same_label", [993, 1000])
def test_model_folder_follows_the_verdict_of_the_export(tmp_path, monkeypatch, same_label):
    """Con pesos de 8 bits basta el 99 %: decide el exportador, que deja el veredicto escrito."""
    monkeypatch.setattr(preparar_vercel, "BUILD", tmp_path / "build")
    artifact = tmp_path / "modelo"
    artifact.mkdir()
    for name in ("model.onnx", "model.onnx.pesos-00", "tokenizer.json"):
        (artifact / name).write_text("{}")
    parity = {"texts": 1000, "same_label": same_label, "max_abs_diff": 0.2, "tolerance": None, "passed": True}
    meta = {
        "model_version": "xlmr-prueba",
        "onnx": {"files": ["model.onnx", "model.onnx.pesos-00"], "parity": parity},
    }
    (artifact / "ideographco.json").write_text(json.dumps(meta))
    folder = build_modelo(artifact)
    assert (folder / "modelo" / "model.onnx.pesos-00").is_file()
    # El servicio importa estos módulos al arrancar: sin ellos la función no sube.
    assert (folder / "inference" / "outlet_templates.py").is_file()
    assert not (folder / "inference" / "export_onnx.py").exists()

    meta["onnx"]["parity"] = {**parity, "same_label": 980, "passed": False}
    (artifact / "ideographco.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="no pasó la paridad"):
        build_modelo(artifact)


def test_only_public_is_served_as_static_files(tmp_path):
    """Sin esto, Vercel deja descargar los pesos del modelo y la base desde el dominio público."""
    config = json.loads((TEMPLATES / "vercel.json").read_text(encoding="utf-8"))
    assert config["outputDirectory"] == "public"
    common_files(tmp_path, "api_index.py", "requirements-api.txt")
    assert [p.name for p in (tmp_path / "public").iterdir()] == ["robots.txt"]
