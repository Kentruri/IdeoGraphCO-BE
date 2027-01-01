import httpx
import pytest

from src.classifier.client import HttpClassifierClient, MockClassifierClient
from src.core.ids import article_id, slugify
from src.core.schema import IDEOLOGY_CLASSES
from src.core.text import escape_like, normalize_for_search
from src.ingestion.cleaner import clean_article_text
from src.ingestion.pipeline import make_snippet, reading_time_minutes


def test_article_id_deterministic():
    url = "https://www.eltiempo.com/politica/nota-1"
    assert article_id(url) == article_id(url)
    assert len(article_id(url)) == 16


def test_slugify():
    slug = slugify("La reforma pensional: ¿qué sigue?", "a1b2c3d4e5")
    assert slug == "la-reforma-pensional-que-sigue-a1b2c3d4"
    assert slugify("", "abc123") == "noticia-abc123"


def test_mock_classifier_valid_distribution():
    classifier = MockClassifierClient()
    result = classifier.classify("Título", "Texto de prueba sobre política " * 20)
    assert result is not None
    assert set(result.probabilities) == set(IDEOLOGY_CLASSES)
    assert abs(sum(result.probabilities.values()) - 1.0) < 1e-6
    assert result.label == max(result.probabilities, key=result.probabilities.get)
    # Determinista: mismo texto → misma salida
    again = classifier.classify("Título", "Texto de prueba sobre política " * 20)
    assert again == result
    # La novena salida es coherente con las ocho: gana si supera a la mayor,
    # que entre las nueve vale (1 - p) por su probabilidad.
    no_frame = result.sin_encuadre
    top = (1 - no_frame["probability"]) * max(result.probabilities.values())
    assert no_frame["predicted"] == (no_frame["probability"] > top)


def test_mock_classifier_predicts_both_with_and_without_frame():
    """Para probar el aviso de «sin encuadre» sin el modelo real hacen falta los dos casos."""
    results = [MockClassifierClient().classify(f"Titular {i}", "Texto") for i in range(200)]
    share = sum(r.sin_encuadre["predicted"] for r in results) / len(results)
    assert 0.1 < share < 0.4


def test_make_snippet_word_boundary():
    text = "palabra " * 100
    snippet = make_snippet(text, max_chars=50)
    assert len(snippet) <= 51  # 50 + elipsis
    assert snippet.endswith("…")
    assert make_snippet("corto") == "corto"


def test_reading_time():
    assert reading_time_minutes("palabra " * 400) == 2
    assert reading_time_minutes("corto") == 1


def test_cleaner_removes_cta():
    text = (
        "El Congreso aprobó la reforma en segundo debate. " * 20
        + "\n\nLea también\n\nOtra noticia sobre farándula\n"
    )
    cleaned = clean_article_text(text)
    assert "Lea también" not in cleaned
    assert "Congreso" in cleaned


def test_cleaner_start_marker_mid_article_preserved():
    # Una línea suelta "Entrevista" en medio del cuerpo NO debe borrar
    # la primera mitad del artículo.
    body_start = "Primer párrafo con contenido importante del artículo. " * 10
    text = body_start + "\nEntrevista\n" + "Segundo bloque del artículo. " * 10
    cleaned = clean_article_text(text)
    assert "Primer párrafo" in cleaned


def test_cleaner_start_marker_at_top_removed():
    text = "El Tiempo\nNoticia\n" + "Cuerpo real del artículo político. " * 20
    cleaned = clean_article_text(text)
    assert not cleaned.startswith("El Tiempo")
    assert "Cuerpo real" in cleaned


def test_normalize_for_search():
    assert normalize_for_search("Última HORA  del Congreso") == "ultima hora del congreso"
    assert escape_like("50%_a") == "50\\%\\_a"


@pytest.fixture()
def classify_with(monkeypatch):
    """Lo que entiende el cliente HTTP si el servicio responde la base más `overrides`."""

    def _classify(**overrides):
        payload = {
            "label": "populismo",
            "probabilities": {cls: 0.125 for cls in IDEOLOGY_CLASSES},
            "model_version": "x",
            **overrides,
        }

        def fake_post(url, json=None, timeout=None):
            return httpx.Response(200, json=payload, request=httpx.Request("POST", url))

        monkeypatch.setattr(httpx, "post", fake_post)
        return HttpClassifierClient("http://clasificador.test").classify("t", "texto")

    return _classify


def test_http_classifier_rejects_invalid_label(classify_with):
    assert classify_with(label="neutral") is None  # fuera de las 8 clases
    # La novena salida nunca es la etiqueta: va en su campo.
    assert classify_with(label="sin_encuadre") is None


def test_http_classifier_reads_the_ninth_output(classify_with):
    no_frame = {"probability": 0.62, "predicted": True}
    result = classify_with(sin_encuadre=no_frame)
    assert result.label == "populismo"
    assert set(result.probabilities) == set(IDEOLOGY_CLASSES)
    assert result.sin_encuadre == no_frame


def test_http_classifier_accepts_an_eight_output_service(classify_with):
    assert classify_with().sin_encuadre is None  # un servicio anterior al campo
    assert classify_with(sin_encuadre=None).sin_encuadre is None


@pytest.mark.parametrize(
    "no_frame",
    [
        0.62,
        {"probability": 1.2, "predicted": True},
        {"probability": "0.62", "predicted": True},
        {"probability": True, "predicted": True},
        {"probability": 0.62, "predicted": "sí"},
        {"probability": 0.62},
    ],
)
def test_http_classifier_rejects_a_malformed_ninth_output(classify_with, no_frame):
    assert classify_with(sin_encuadre=no_frame) is None


def test_http_classifier_rejects_a_ninth_class_among_the_eight(classify_with):
    probabilities = {cls: 0.1 for cls in IDEOLOGY_CLASSES} | {"sin_encuadre": 0.2}
    assert classify_with(probabilities=probabilities) is None
