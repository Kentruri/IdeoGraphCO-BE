"""Exportación a ONNX: pesos de 8 bits y reparto en archivos de menos de 100 MB (límite de Vercel).

Necesita torch, onnx y onnxruntime (el entorno de ML); en el del backend se salta.
"""

import json

import pytest

pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
np = pytest.importorskip("numpy")

from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from inference import export_onnx  # noqa: E402
from src.core.schema import CLASSES_WITH_NO_FRAME  # noqa: E402


def _tiny_model(weights):
    nodes, inits, prev = [], [], "x"
    for index, matrix in enumerate(weights):
        inits.append(numpy_helper.from_array(matrix, f"w{index}"))
        nodes.append(helper.make_node("MatMul", [prev, f"w{index}"], [f"h{index}"]))
        prev = f"h{index}"
    graph = helper.make_graph(
        nodes,
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 64])],
        [helper.make_tensor_value_info(prev, TensorProto.FLOAT, [1, 64])],
        inits,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def _run(path, **inputs):
    return ort.InferenceSession(str(path)).run(None, inputs)[0]


def test_weights_are_split_under_the_limit_and_give_the_same_output(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    weights = [rng.standard_normal((64, 64)).astype(np.float32) for _ in range(5)]  # 16 KB cada uno
    single = tmp_path / "single.onnx"
    onnx.save(_tiny_model(weights), str(single))
    monkeypatch.setattr(export_onnx, "SHARD_BYTES", 40_000)
    monkeypatch.setattr(export_onnx, "ALIGN", 4096)
    out = tmp_path / "out"
    out.mkdir()

    files = export_onnx.save_sharded(_tiny_model(weights), out)

    assert files[0] == "model.onnx" and len(files) == 4  # grafo + 3 archivos: 2, 2 y 1 tensores
    assert all((out / name).stat().st_size <= 40_000 for name in files[1:])
    model = onnx.load(str(out / "model.onnx"), load_external_data=False)
    for tensor in model.graph.initializer:
        location = {entry.key: entry.value for entry in tensor.external_data}
        assert tensor.data_location == TensorProto.EXTERNAL
        assert int(location["offset"]) % 4096 == 0
    x = rng.standard_normal((1, 64)).astype(np.float32)
    assert np.array_equal(_run(single, x=x), _run(out / "model.onnx", x=x))


def test_a_tensor_over_the_upload_limit_stops_the_export(tmp_path, monkeypatch):
    monkeypatch.setattr(export_onnx, "MAX_TENSOR_BYTES", 10_000)
    with pytest.raises(SystemExit, match="no cabe"):
        export_onnx.save_sharded(_tiny_model([np.ones((64, 64), dtype=np.float32)]), tmp_path)


def _tiny_encoder(rng):
    """Tabla de embeddings → capa grande → capa de salida chica, como el modelo real."""
    table = rng.standard_normal((300, 96)).astype(np.float32)
    table[7] = 0  # una fila de ceros no debe dividir por cero
    hidden = rng.standard_normal((96, 80)).astype(np.float32)  # 96 entradas: 3 bloques de 32
    head = rng.standard_normal((80, 9)).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["tabla", "ids"], ["e"]),
            helper.make_node("MatMul", ["e", "capa"], ["h"]),
            helper.make_node("MatMul", ["h", "salida"], ["logits"]),
        ],
        "encoder",
        [helper.make_tensor_value_info("ids", TensorProto.INT64, [None, None])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, None, 9])],
        [
            numpy_helper.from_array(table, "tabla"),
            numpy_helper.from_array(hidden, "capa"),
            numpy_helper.from_array(head, "salida"),
        ],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


@pytest.fixture()
def small_limits(monkeypatch):
    """Los mismos cortes que con el modelo real, a la escala del de prueba."""
    monkeypatch.setattr(export_onnx, "MIN_QUANTIZED_WEIGHTS", 1_000)
    monkeypatch.setattr(export_onnx, "MIN_QUANTIZED_TABLE", 10_000)
    monkeypatch.setattr(export_onnx, "SHARD_BYTES", 12_000)
    monkeypatch.setattr(export_onnx, "MAX_TENSOR_BYTES", 12_000)
    monkeypatch.setattr(export_onnx, "ALIGN", 1024)


def test_eight_bit_weights_keep_the_output_close(tmp_path, small_limits):
    rng = np.random.default_rng(0)
    single = tmp_path / "single.onnx"
    onnx.save(_tiny_encoder(rng), str(single))
    model = _tiny_encoder(np.random.default_rng(0))
    export_onnx.quantize_weights(model)
    out = tmp_path / "out"
    out.mkdir()
    files = export_onnx.save_sharded(model, out)

    # 300 x 96 bytes no caben en 12.000: la tabla va en tres partes, por columnas.
    shapes = {t.name: list(t.dims) for t in model.graph.initializer}
    assert [shapes[f"tabla.q8.{i}"] for i in range(3)] == [[300, 32]] * 3
    assert shapes["tabla.escalas"] == [300, 1]
    assert shapes["capa.q8"] == [80, 3, 32] and shapes["capa.escalas"] == [80, 3]
    assert shapes["salida"] == [80, 9]  # la capa de salida sigue en fp32
    assert "tabla" not in shapes and "capa" not in shapes
    assert all((out / name).stat().st_size <= 12_000 for name in files[1:])

    (node,) = [n for n in model.graph.node if n.op_type == "MatMulNBits"]
    attributes = {attr.name: attr.i for attr in node.attribute}
    assert attributes == {"K": 96, "N": 80, "bits": 8, "block_size": 32, "accuracy_level": 1}

    ids = np.array([[0, 7, 299, 12], [5, 5, 1, 150]], dtype=np.int64)
    expected, got = _run(single, ids=ids), _run(out / "model.onnx", ids=ids)
    assert got.shape == (2, 4, 9)
    assert np.abs(got - expected).max() < 0.02 * np.abs(expected).max()
    assert not np.array_equal(got, expected)


def test_quantized_blocks_follow_the_matmulnbits_layout():
    weight = np.zeros((40, 2), dtype=np.float32)  # 40 entradas: un bloque lleno y otro a medias
    weight[0, 0], weight[1, 0] = 1.27, -0.64
    weight[39, 1] = -2.54
    blocks, scales = export_onnx.quantize_blocks(weight)
    assert blocks.dtype == np.uint8 and blocks.shape == (2, 2, 32) and scales.shape == (2, 2)
    assert scales[0, 0] == pytest.approx(0.01) and scales[1, 1] == pytest.approx(0.02)
    assert list(blocks[0, 0, :3]) == [255, 64, 128]  # el cero es 128
    assert blocks[1, 1, 7] == 1  # -127 + 128
    assert (blocks[0, 1] == 128).all() and scales[0, 1] == 1  # un bloque de ceros


def test_a_graph_without_large_weights_stops_the_export():
    with pytest.raises(SystemExit, match="No encontré pesos"):
        export_onnx.quantize_weights(_tiny_model([np.ones((64, 64), dtype=np.float32)]))


class _FakeCandidate:
    """Responde de memoria: lo que predice para cada texto."""

    def __init__(self, answers):
        self._answers = answers

    def predict_proba(self, title, text):
        return self._answers[text]


def test_parity_against_the_predictions_of_the_run(tmp_path):
    def probs(top, value=0.6):
        rest = (1 - value) / 8
        return {name: value if name == top else rest for name in CLASSES_WITH_NO_FRAME}

    predictions, dataset = tmp_path / "val_predictions.jsonl", tmp_path / "dataset.jsonl"
    rows = [{"id": "a", "probs": probs("populismo")}, {"id": "b", "probs": probs("sin_encuadre")}]
    predictions.write_text("\n".join(map(json.dumps, rows)) + "\n")
    notes = [{"id": key, "title": f"T{key}", "text": f"texto {key}"} for key in "cba"]
    dataset.write_text("\n".join(map(json.dumps, notes)) + "\n")

    cases = export_onnx.run_cases(predictions, dataset, CLASSES_WITH_NO_FRAME)
    assert [(title, text) for title, text, _ in cases] == [("Ta", "texto a"), ("Tb", "texto b")]
    answers = {"texto a": list(probs("populismo", 0.5).values()), "texto b": list(probs("globalismo").values())}
    parity = export_onnx.check_parity(_FakeCandidate(answers), cases)
    assert parity["texts"] == 2 and parity["same_label"] == 1
    assert parity["same_response_4_decimals"] == 0
    assert parity["max_abs_diff"] == pytest.approx(0.55)

    dataset.write_text(json.dumps(notes[0]) + "\n")
    with pytest.raises(SystemExit, match="no tiene 2"):
        export_onnx.run_cases(predictions, dataset, CLASSES_WITH_NO_FRAME)
