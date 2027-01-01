"""Plantilla constante de cada medio: la limpieza que el modelo final espera del cuerpo.

Los casos son los de `tests/test_dedup_and_quality.py` del repo IdeoGraphCO. La
última prueba compara el código con el de allá si ese repo está en local.
"""

import ast
import os
from pathlib import Path

import pytest

from inference import outlet_templates
from inference.model_input import (
    STRIPS_BOILERPLATE,
    build_clean_model_input,
    build_model_input,
    input_builder,
)
from inference.outlet_templates import strip_outlet_boilerplate

PARRAFO_A = "El Congreso aprobó en último debate la reforma que presentó el Gobierno."
PARRAFO_B = "La oposición anunció que demandará el trámite ante la Corte Constitucional."


@pytest.mark.parametrize(
    "line",
    [
        "Los puntos clave serán generados automáticamente por IA y revisados por la redacción de El Frente",
        "Anuncios.",
        "¡Con dignidad, cumplimos!",
        "Lea los comentarios",
        "- Compartir en Facebook",
        "🤖 Nuestra IA te resume el artículo.",
        "Pico y Placa Medellín\nviernes\n7 y 9",
        "Gracias por valorar La Opinión Digital. Suscríbase",
        "(Fin)",
        "[12]",
        "-",
        # Enlaces a otra nota con su titular en la misma línea
        "Le sugerimos: Ejército captura a dos personas en el Cesar",
        "(Leer también: el SENA inaugura megasede en Ciudad Verde)",
        "TAMBIÉN LE PUEDE INTERESAR: No paran los secuestros",
    ],
)
def test_template_lines_go_away(line):
    assert strip_outlet_boilerplate(f"{PARRAFO_A}\n{line}\n{PARRAFO_B}") == f"{PARRAFO_A}\n{PARRAFO_B}"


@pytest.mark.parametrize(
    "prose",
    [
        "Además: el proyecto baja la edad de pensión para las mujeres rurales.",
        "En contexto: la reforma ya había sido archivada dos veces en el Senado.",
        "Conozca la historia de los líderes que defendieron la sustitución de cultivos.",
        "Leer es un derecho: así lo dijo la ministra al abrir la biblioteca de Quibdó.",
        f"{PARRAFO_A}\n20 agosto, 2026\n{PARRAFO_B}",
    ],
)
def test_prose_stays(prose):
    assert strip_outlet_boilerplate(prose) == prose


def test_headlines_of_other_notes_go_away():
    block = "Lo Destacado\nDescubren en Argentina restos de un dinosaurio gigante\nOtra nota"
    assert strip_outlet_boilerplate(f"{PARRAFO_A}\n{PARRAFO_B}\n{block}") == f"{PARRAFO_A}\n{PARRAFO_B}"
    before = f"Titular ajeno\n18 agosto, 2026Otro titular\n20 agosto, 2026{PARRAFO_A}\n{PARRAFO_B}"
    assert strip_outlet_boilerplate(before) == f"{PARRAFO_A}\n{PARRAFO_B}"


def test_is_idempotent():
    once = strip_outlet_boilerplate(f"{PARRAFO_A}\nAnuncios.\n\n\n\n{PARRAFO_B}  \nFIN")
    assert once == f"{PARRAFO_A}\n\n{PARRAFO_B}"
    assert strip_outlet_boilerplate(once) == once


def test_the_artifact_chooses_the_input():
    dirty = f"{PARRAFO_A}\nAnuncios."
    assert input_builder({}) is build_model_input  # artefactos anteriores al campo
    assert input_builder({STRIPS_BOILERPLATE: False}) is build_model_input
    assert input_builder({STRIPS_BOILERPLATE: True}) is build_clean_model_input
    assert build_model_input("Titular", dirty) == f"Titular\n\n{dirty}"
    assert build_clean_model_input("Titular", dirty) == f"Titular\n\n{PARRAFO_A}"
    assert build_clean_model_input("Titular", None) == "Titular"


# ---------------------------------------------------------------------------
# Paridad con el repositorio de ML (solo si está disponible en local)
# ---------------------------------------------------------------------------

_ML_REPO = Path(
    os.environ.get("IDEOGRAPHCO_ML_REPO", Path(__file__).resolve().parents[2] / "IdeoGraphCO")
)


def _definitions(path: Path) -> dict[str, str]:
    """Nombre → código de cada función y constante del módulo, sin comentarios."""
    found = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef):
            found[node.name] = ast.dump(node)
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            found[node.targets[0].id] = ast.dump(node)
    return found


def _ml_definitions(relative: str, marker: str) -> dict[str, str]:
    path = _ML_REPO / relative
    found = _definitions(path) if path.is_file() else {}
    if marker not in found:
        pytest.skip(f"el repositorio de ML no está en local o su copia no tiene {marker}")
    return found


def test_cleaning_matches_the_training_repo():
    training = _ml_definitions("src/scraper/cleaner.py", "strip_outlet_boilerplate")
    copied = _definitions(Path(outlet_templates.__file__))
    assert copied == {name: training.get(name) for name in copied}


def test_composition_matches_the_training_repo():
    training = _ml_definitions("src/core/text.py", "build_model_input")
    copied = _definitions(Path(outlet_templates.__file__).with_name("model_input.py"))
    shared = ("_TITLE_TAIL", "_MINOR_WORDS", "_SENTENCE_END", "strip_outlet_suffix", "_normalize",
              "build_model_input")
    assert {name: copied[name] for name in shared} == {name: training.get(name) for name in shared}
