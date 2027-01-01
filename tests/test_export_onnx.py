"""Reparto de los pesos ONNX en archivos de menos de 100 MB (límite de Vercel).

Necesita torch, onnx y onnxruntime (el entorno de ML); en el del backend se salta.
"""

import pytest

pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
np = pytest.importorskip("numpy")

from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from inference import export_onnx  # noqa: E402


def _tiny_model(path, weights):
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
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)]), str(path))


def test_weights_are_split_under_the_limit_and_give_the_same_output(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    weights = [rng.standard_normal((64, 64)).astype(np.float32) for _ in range(5)]  # 16 KB cada uno
    single = tmp_path / "single.onnx"
    _tiny_model(single, weights)
    monkeypatch.setattr(export_onnx, "SHARD_BYTES", 40_000)
    monkeypatch.setattr(export_onnx, "ALIGN", 4096)
    out = tmp_path / "out"
    out.mkdir()

    files = export_onnx.save_sharded(single, out)

    assert files[0] == "model.onnx" and len(files) == 4  # grafo + 3 archivos: 2, 2 y 1 tensores
    assert all((out / name).stat().st_size <= 40_000 for name in files[1:])
    model = onnx.load(str(out / "model.onnx"), load_external_data=False)
    for tensor in model.graph.initializer:
        location = {entry.key: entry.value for entry in tensor.external_data}
        assert tensor.data_location == TensorProto.EXTERNAL
        assert int(location["offset"]) % 4096 == 0
    x = rng.standard_normal((1, 64)).astype(np.float32)
    expected = ort.InferenceSession(str(single)).run(None, {"x": x})[0]
    got = ort.InferenceSession(str(out / "model.onnx")).run(None, {"x": x})[0]
    assert np.array_equal(expected, got)


def test_a_tensor_over_the_upload_limit_stops_the_export(tmp_path, monkeypatch):
    single = tmp_path / "single.onnx"
    _tiny_model(single, [np.ones((64, 64), dtype=np.float32)])
    monkeypatch.setattr(export_onnx, "MAX_TENSOR_BYTES", 10_000)
    with pytest.raises(SystemExit, match="no cabe"):
        export_onnx.save_sharded(single, tmp_path)
