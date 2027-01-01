"""Predictor ONNX: ventanas, promedio y respuesta, sin onnxruntime ni el modelo.

La paridad con el predictor de PyTorch se comprueba al exportar
(`python -m inference.export_onnx --check-db …`), con el modelo real.
"""

import math
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from inference import api
from inference.model_input import STRIPS_BOILERPLATE
from inference.predictor_onnx import OnnxIdeologyPredictor
from inference.result import check_classes, to_classify_response
from src.core.schema import CLASSES_WITH_NO_FRAME, IDEOLOGY_CLASSES

META = {
    "model_version": "beto-prueba",
    "classes": list(IDEOLOGY_CLASSES),
    "chunking": {"chunk_size": 8, "chunk_stride": 4, "max_chunks": 3, "strategy": "sliding_window"},
    "onnx": {"cls_id": 4, "sep_id": 5, "pad_id": 1, "cls_at_end": False},
}


class _FakeTokenizer:
    """Un token por palabra: el id es el largo de la palabra + 100."""

    def __init__(self):
        self.configured = []

    def no_truncation(self):
        self.configured.append("no_truncation")

    def no_padding(self):
        self.configured.append("no_padding")

    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return SimpleNamespace(ids=[100 + len(word) for word in text.split()])


def _predictor(meta=META):
    return OnnxIdeologyPredictor.from_components(meta, _FakeTokenizer(), session=None)


def test_response_sums_one_and_gives_the_residual_to_the_winner():
    probs = [0.33333, 0.33333, 0.33334] + [0.0] * 5
    response = to_classify_response(probs, "v1")
    assert response["label"] == IDEOLOGY_CLASSES[2]
    assert abs(sum(response["probabilities"].values()) - 1.0) < 1e-9
    assert all(round(p, 4) == p for p in response["probabilities"].values())
    assert response["model_version"] == "v1"
    assert response["sin_encuadre"] is None


@pytest.mark.parametrize(
    ("ninth", "predicted"),
    [(0.5, True), (0.3, False), (0.9999999, True), (0.0, False)],
)
def test_ninth_output_goes_apart_and_the_eight_still_sum_one(ninth, predicted):
    """Las ocho se reparten lo que deja sin_encuadre, en la misma proporción."""
    shares = [0.02, 0.6, 0.2, 0.08, 0.04, 0.03, 0.02, 0.01]
    response = to_classify_response([(1 - ninth) * share for share in shares] + [ninth], "v9")
    assert response["label"] == "institucionalismo"
    assert list(response["probabilities"]) == IDEOLOGY_CLASSES
    assert list(response["probabilities"].values()) == pytest.approx(shares)
    assert abs(sum(response["probabilities"].values()) - 1.0) < 1e-9
    assert response["sin_encuadre"] == {"probability": round(ninth, 4), "predicted": predicted}


def test_another_number_of_outputs_is_an_error():
    with pytest.raises(ValueError):
        to_classify_response([0.1] * 10, "v10")


def test_tokenizer_runs_without_truncation_or_padding():
    predictor = _predictor()
    assert predictor.tokenizer.configured == ["no_truncation", "no_padding"]


def test_windows_follow_the_artifact_chunking_with_special_tokens():
    predictor = _predictor()
    windows = predictor._windows("a " * 20)  # 20 tokens de id 101
    # chunk_size 8 → 6 de contenido; stride 4; tope de 3 ventanas
    assert len(windows) == 3
    assert all(w[0] == 4 and w[-1] == 5 and len(w) == 8 for w in windows)


def test_cls_at_end_puts_sep_then_cls_last():
    meta = {**META, "onnx": {**META["onnx"], "cls_at_end": True}}
    windows = _predictor(meta)._windows("hola mundo")
    assert windows == [[104, 105, 5, 4]]


def test_probabilities_are_the_softmax_of_the_mean_window_logits():
    predictor = _predictor()
    window_logits = iter([[1.0] + [0.0] * 7, [3.0] + [0.0] * 7])
    predictor._window_logits = lambda seq: next(window_logits)
    probs = predictor.predict_proba("Titular", "uno dos tres cuatro cinco seis siete ocho nueve")
    expected_top = math.exp(2.0) / (math.exp(2.0) + 7)
    assert probs[0] == pytest.approx(expected_top)
    assert sum(probs) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "classes",
    [
        list(reversed(IDEOLOGY_CLASSES)),
        ["sin_encuadre", *IDEOLOGY_CLASSES],  # la novena va al final
        [*IDEOLOGY_CLASSES, "otra"],
        IDEOLOGY_CLASSES[:7],
    ],
)
def test_class_order_mismatch_fails_on_load(classes):
    with pytest.raises(ValueError, match="orden de clases"):
        _predictor({**META, "classes": classes})


def test_outputs_must_match_the_declared_classes():
    check_classes(list(IDEOLOGY_CLASSES), 8)
    check_classes(list(CLASSES_WITH_NO_FRAME), 9)
    with pytest.raises(ValueError, match="9 salidas"):
        check_classes(list(IDEOLOGY_CLASSES), 9)


def test_a_nine_output_artifact_classifies_with_the_ninth_apart():
    predictor = _predictor({**META, "classes": list(CLASSES_WITH_NO_FRAME)})
    predictor._window_logits = lambda seq: [0.0, 2.0] + [0.0] * 6 + [4.0]
    response = predictor.classify("Titular", "uno dos tres")
    assert response["label"] == "institucionalismo"
    total = math.exp(4.0) + math.exp(2.0) + 7
    assert response["sin_encuadre"] == {"probability": round(math.exp(4.0) / total, 4), "predicted": True}
    expected = math.exp(2.0) / (math.exp(2.0) + 7)  # el softmax de las ocho, sin la novena
    assert response["probabilities"]["institucionalismo"] == pytest.approx(expected, abs=5e-4)


@pytest.mark.parametrize(
    ("meta", "expected"),
    [
        (META, "Titular\n\nEl Congreso votó.\nAnuncios."),
        ({**META, STRIPS_BOILERPLATE: True}, "Titular\n\nEl Congreso votó."),
    ],
)
def test_the_artifact_says_if_the_outlet_boilerplate_is_stripped(meta, expected):
    """Un modelo entrenado sin esa limpieza, como beto-cribado-s42, recibe el texto de siempre."""
    predictor = _predictor(meta)
    seen = []
    predictor._windows = lambda text: seen.append(text) or [[4, 5]]
    predictor._window_logits = lambda seq: [0.0] * 8
    predictor.predict_proba("Titular", "El Congreso votó.\nAnuncios.")
    assert seen == [expected]


def test_pytorch_artifact_is_rejected():
    meta = {key: value for key, value in META.items() if key != "onnx"}
    with pytest.raises(ValueError, match="no es ONNX"):
        _predictor(meta)


def test_service_loads_the_onnx_predictor_when_asked(monkeypatch, tmp_path):
    loaded = {}

    class _FakeOnnxPredictor:
        model_version = "onnx-prueba"

        def __init__(self, artifact, threads=None):
            loaded.update(artifact=artifact, threads=threads)

    monkeypatch.setattr("inference.predictor_onnx.OnnxIdeologyPredictor", _FakeOnnxPredictor)
    monkeypatch.setenv("IDEOGRAPH_RUNTIME", "onnx")
    monkeypatch.setenv("IDEOGRAPH_THREADS", "1")
    monkeypatch.setenv("IDEOGRAPH_ARTIFACT", str(tmp_path))
    api._state["predictor"] = None
    try:
        with TestClient(api.app) as client:
            assert client.get("/health").json() == {"status": "ok", "model_version": "onnx-prueba"}
    finally:
        api._state["predictor"] = None
    assert loaded == {"artifact": str(tmp_path), "threads": 1}
