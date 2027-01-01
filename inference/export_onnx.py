"""Exporta el artefacto del servicio a ONNX y comprueba la paridad.

    python -m inference.export_onnx --artifact models/beto-cribado-s42 \\
        --out models/beto-cribado-s42-onnx --check-db data/ideographco.db

    python -m inference.export_onnx --artifact models/<nuevo> --bits 8 \\
        --out models/<nuevo>-onnx8 --threads 8 \\
        --check-run <corrida>/val_predictions.jsonl <paquete>/dataset_9clases.jsonl

Escribe en --out:

- `model.onnx`: encoder + [CLS] + capa lineal; recibe ventanas y devuelve sus
  logits. El promedio de las ventanas y el softmax quedan en
  `OnnxIdeologyPredictor`, para poder correr las ventanas de a una.
- `model.onnx.pesos-NN`: los pesos, repartidos en archivos de menos de
  100 MB (Vercel no acepta archivos más grandes al subir un despliegue). El
  grafo los referencia como datos externos y onnxruntime los lee de ahí.
- `tokenizer.json`: el tokenizador del encoder.
- `ideographco.json`: el del artefacto (clases, troceo, versión, procedencia)
  más la sección `onnx` (ids especiales, versiones y resultado de la paridad).

Con --bits 32 (por defecto) los pesos son los mismos del checkpoint. Con --bits 8
cada peso ocupa un byte (ver `quantize_weights`) y las cuentas siguen en fp32,
así que el modelo cabe en menos memoria pero no corre más rápido. No es la
cuantización dinámica de onnxruntime: esa también redondea las activaciones, y
con el XLM-RoBERTa large cambió la clase en 27 de 300 noticias.

La paridad se mide contra `IdeologyPredictor` en CPU sobre los artículos de
--check-db (o unos textos de prueba), o contra las predicciones de validación que
guardó la corrida (--check-run). Con 32 bits exige la misma clase en todos y una
diferencia máxima por debajo de --tolerance; con 8 bits, la misma clase en al
menos el 99 %. Si falla, sale con código 1 y el artefacto no se debe usar.

Solo corre en local: necesita PyTorch y transformers (los del servicio) más
onnx, onnxscript y onnxruntime.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import tempfile
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from inference.predictor import ARTIFACT_META, IdeologyPredictor
from inference.predictor_onnx import ONNX_MODEL, TOKENIZER, OnnxIdeologyPredictor
from inference.result import to_classify_response

OPSET = 18
# Vercel rechaza al subir cualquier archivo de más de 100 MB (plan Hobby).
SHARD_BYTES = 96_000_000
MAX_TENSOR_BYTES = 99_000_000
# Cada tensor empieza en un múltiplo de 64 KiB dentro de su archivo, por si
# onnxruntime decide mapearlo en memoria.
ALIGN = 64 * 1024

# Pesos de 8 bits: una escala por cada 32 pesos seguidos de una misma salida.
BLOCK_SIZE = 32
# accuracy_level de MatMulNBits: 1 = las cuentas en fp32, sin redondear las
# activaciones (4 sería int8: más rápido y menos fiel).
FP32_COMPUTE = 1
# Lo que pesa menos se queda en fp32: la capa de salida y las posiciones.
MIN_QUANTIZED_WEIGHTS = 500_000
MIN_QUANTIZED_TABLE = 5_000_000

# Qué fracción de los textos debe conservar la clase para dar por bueno el artefacto.
MIN_SAME_LABEL = {32: 1.0, 8: 0.99}

# Textos de prueba si no hay base: corto, medio y uno que llena las 16 ventanas.
_SAMPLE_TEXTS = [
    ("Gobierno radica reforma", "El Gobierno radicó en el Congreso la reforma a la salud."),
    (
        "Debate en el Senado",
        "La oposición criticó la propuesta del Ejecutivo y pidió más control fiscal. " * 30,
    ),
    (
        "Elecciones regionales",
        "Los partidos presentaron sus candidatos a gobernaciones y alcaldías del país. " * 600,
    ),
]


class _WindowLogits(torch.nn.Module):
    """Ventanas → logits por ventana: el forward de IdeologyPredictor sin el promedio."""

    def __init__(self, predictor: IdeologyPredictor) -> None:
        super().__init__()
        self.encoder = predictor.encoder
        self.classifier = predictor.classifier
        self.cls_at_end = predictor._cls_at_end

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.cls_at_end:
            last = attention_mask.sum(dim=1).clamp(min=1) - 1
            cls = hidden[torch.arange(hidden.size(0), device=hidden.device), last]
        else:
            cls = hidden[:, 0]
        return self.classifier(cls)


def export(predictor: IdeologyPredictor, out: Path, bits: int = 32) -> list[str]:
    """Escribe model.onnx y sus archivos de pesos en `out`; devuelve sus nombres."""
    import onnx

    module = _WindowLogits(predictor).eval()
    sample = [predictor._cls_id] + [predictor._pad_id + 1] * 30 + [predictor._sep_id]
    input_ids = torch.tensor([sample, sample], dtype=torch.long)
    windows = torch.export.Dim("windows", max=predictor.max_chunks)
    tokens = torch.export.Dim("tokens", max=predictor.chunk_size)
    with tempfile.TemporaryDirectory() as tmp:
        single = Path(tmp) / ONNX_MODEL
        torch.onnx.export(
            module,
            (input_ids, torch.ones_like(input_ids)),
            str(single),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_shapes={
                "input_ids": {0: windows, 1: tokens},
                "attention_mask": {0: windows, 1: tokens},
            },
            opset_version=OPSET,
            dynamo=True,
            # Un .onnx no admite más de 2 GB: los pesos salen en otro archivo y
            # onnx.load los vuelve a juntar en memoria.
            external_data=True,
        )
        model = onnx.load(str(single))
    if bits == 8:
        quantize_weights(model)
    return save_sharded(model, out)


def quantize_blocks(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Peso [entradas, salidas] → bloques uint8 y escalas, como los pide MatMulNBits.

    Cada salida se parte en bloques de BLOCK_SIZE entradas seguidas y cada bloque
    lleva su escala. Es simétrica: el cero es 128, el valor que MatMulNBits
    supone si no recibe otro. Devuelve [salidas, bloques, BLOCK_SIZE] y
    [salidas, bloques].
    """
    inputs, outputs = weight.shape
    blocks = -(-inputs // BLOCK_SIZE)
    padded = np.zeros((outputs, blocks * BLOCK_SIZE), dtype=np.float32)
    padded[:, :inputs] = weight.T
    padded = padded.reshape(outputs, blocks, BLOCK_SIZE)
    scales = _scales(padded, axis=2)
    return (np.rint(padded / scales) + 128).astype(np.uint8), scales[:, :, 0]


def quantize_rows(table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tabla de embeddings [vocabulario, dimensión] → int8 y una escala por fila."""
    scales = _scales(table, axis=1)
    return np.rint(table / scales).astype(np.int8), scales


def _scales(values: np.ndarray, axis: int) -> np.ndarray:
    scales = np.abs(values).max(axis=axis, keepdims=True) / np.float32(127)
    return np.where(scales == 0, np.float32(1), scales).astype(np.float32)


def quantize_weights(model) -> None:
    """Pasa a 8 bits las capas lineales y la tabla de embeddings del grafo.

    - Cada MatMul por un peso fijo pasa a MatMulNBits, con las cuentas en fp32.
    - El Gather de la tabla de embeddings lee la fila en int8 y la multiplica por
      su escala. La tabla se parte por columnas en tensores de menos de 100 MB,
      que se vuelven a unir después de leer la fila: unirlos antes reconstruiría
      la tabla entera en memoria.
    """
    from onnx import TensorProto, helper, numpy_helper

    graph = model.graph
    weights = {tensor.name: tensor for tensor in graph.initializer}
    nodes, tensors, replaced = [], [], set()

    for node in graph.node:
        name = {"MatMul": node.input[1:2], "Gather": node.input[0:1]}.get(node.op_type)
        tensor = weights.get(name[0]) if name else None
        minimum = MIN_QUANTIZED_WEIGHTS if node.op_type == "MatMul" else MIN_QUANTIZED_TABLE
        if tensor is None or len(tensor.dims) != 2 or np.prod(tensor.dims) < minimum:
            nodes.append(node)
            continue

        array = numpy_helper.to_array(tensor)
        replaced.add(tensor.name)
        if node.op_type == "MatMul":
            blocks, scales = quantize_blocks(array)
            tensors += [
                numpy_helper.from_array(blocks, f"{tensor.name}.q8"),
                numpy_helper.from_array(scales, f"{tensor.name}.escalas"),
            ]
            nodes.append(
                helper.make_node(
                    "MatMulNBits",
                    [node.input[0], tensors[-2].name, tensors[-1].name],
                    list(node.output),
                    name=node.name,
                    domain="com.microsoft",
                    K=array.shape[0],
                    N=array.shape[1],
                    bits=8,
                    block_size=BLOCK_SIZE,
                    accuracy_level=FP32_COMPUTE,
                )
            )
            continue

        if any(attr.name == "axis" and attr.i != 0 for attr in node.attribute):
            sys.exit(f"{node.name} no lee la tabla por filas: no sé pasarla a 8 bits")
        rows, scales = quantize_rows(array)
        ids, prefix = node.input[1], f"{tensor.name}.q8"
        parts = []
        for index, part in enumerate(np.array_split(rows, -(-rows.nbytes // SHARD_BYTES), axis=1)):
            tensors.append(numpy_helper.from_array(part, f"{prefix}.{index}"))
            parts.append(f"{prefix}.fila.{index}")
            nodes.append(helper.make_node("Gather", [tensors[-1].name, ids], parts[-1:]))
        tensors.append(numpy_helper.from_array(scales, f"{tensor.name}.escalas"))
        nodes += [
            helper.make_node("Concat", parts, [f"{prefix}.fila"], axis=-1),
            helper.make_node("Cast", [f"{prefix}.fila"], [f"{prefix}.fp32"], to=TensorProto.FLOAT),
            helper.make_node("Gather", [tensors[-1].name, ids], [f"{prefix}.escala"]),
            helper.make_node("Mul", [f"{prefix}.fp32", f"{prefix}.escala"], list(node.output)),
        ]

    if not replaced:
        sys.exit("No encontré pesos que pasar a 8 bits: ¿cambió el grafo que escribe torch.onnx?")
    for index in reversed(range(len(graph.initializer))):
        if graph.initializer[index].name in replaced:
            del graph.initializer[index]
    graph.initializer.extend(tensors)
    graph.ClearField("node")
    graph.node.extend(nodes)
    model.opset_import.append(helper.make_opsetid("com.microsoft", 1))


def save_sharded(model, out: Path) -> list[str]:
    """Escribe el ONNX con los pesos en archivos de menos de 100 MB."""
    import onnx

    for old in out.glob(f"{ONNX_MODEL}*"):
        old.unlink()
    shards: list[str] = []
    handle = None
    size = 0
    for tensor in model.graph.initializer:
        data = tensor.raw_data
        if len(data) < 1024:
            continue  # los tensores chicos se quedan dentro del grafo
        if len(data) > MAX_TENSOR_BYTES:
            sys.exit(
                f"El tensor {tensor.name} pesa {len(data) / 1e6:.0f} MB: no cabe en un archivo "
                "de menos de 100 MB, así que este modelo no se puede subir a Vercel (prueba --bits 8)"
            )
        padding = (-size) % ALIGN
        if handle is None or size + padding + len(data) > SHARD_BYTES:
            if handle is not None:
                handle.close()
            shards.append(f"{ONNX_MODEL}.pesos-{len(shards):02d}")
            handle = open(out / shards[-1], "wb")  # noqa: SIM115 (se cierra al cambiar de archivo)
            size = padding = 0
        handle.write(b"\0" * padding)
        offset = size + padding
        handle.write(data)
        size = offset + len(data)
        tensor.data_location = onnx.TensorProto.EXTERNAL
        del tensor.external_data[:]
        for key, value in (("location", shards[-1]), ("offset", str(offset)), ("length", str(len(data)))):
            entry = tensor.external_data.add()
            entry.key, entry.value = key, value
        tensor.ClearField("raw_data")
    if handle is not None:
        handle.close()
    onnx.save(model, str(out / ONNX_MODEL))
    return [ONNX_MODEL, *shards]


# Un texto y las probabilidades que se esperan de él.
Case = tuple[str | None, str, list[float]]


def reference_cases(reference: IdeologyPredictor, check_db: Path | None) -> tuple[Iterator[Case], str]:
    """Los textos de la base (o los de prueba) con lo que responde PyTorch."""
    rows, source = _SAMPLE_TEXTS, "PyTorch en textos de prueba"
    if check_db is not None:
        db = sqlite3.connect(f"file:{check_db.resolve()}?mode=ro", uri=True)
        rows = db.execute("SELECT title, text FROM articles WHERE text != '' ORDER BY id").fetchall()
        db.close()
        source = f"PyTorch en {check_db.name}"
    return ((title, text, reference.predict_proba(title, text)) for title, text in rows), source


def run_cases(predictions: Path, dataset: Path, classes: list[str]) -> list[Case]:
    """Las noticias de validación de la corrida con las probabilidades que guardó."""
    with open(predictions, encoding="utf-8") as lines:
        expected = {row["id"]: row["probs"] for row in map(json.loads, lines)}
    with open(dataset, encoding="utf-8") as lines:
        texts = {row["id"]: row for row in map(json.loads, lines) if row["id"] in expected}
    if missing := expected.keys() - texts.keys():
        sys.exit(f"{dataset} no tiene {len(missing)} de las noticias de {predictions.name}")
    return [
        (texts[key].get("title"), texts[key]["text"], [probs[name] for name in classes])
        for key, probs in expected.items()
    ]


def check_parity(candidate: OnnxIdeologyPredictor, cases: Iterable[Case]) -> dict:
    texts = same_label = same_response = 0
    max_diff = 0.0
    for title, text, expected in cases:
        got = candidate.predict_proba(title, text)
        texts += 1
        max_diff = max(max_diff, max(abs(a - b) for a, b in zip(expected, got, strict=True)))
        same_label += _top(expected) == _top(got)
        same_response += to_classify_response(expected, "") == to_classify_response(got, "")
        if texts % 250 == 0:
            print(f"  {texts} textos, {same_label} con la misma clase", flush=True)
    return {
        "texts": texts,
        "same_label": same_label,
        "same_response_4_decimals": same_response,
        "max_abs_diff": max_diff,
    }


def _top(probs: list[float]) -> int:
    return max(range(len(probs)), key=lambda i: probs[i])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--artifact", type=Path, required=True,
                        help="Artefacto de PyTorch (salida de inference.export_checkpoint)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bits", type=int, choices=sorted(MIN_SAME_LABEL), default=32,
                        help="Bits de cada peso (las cuentas siempre son en fp32)")
    check = parser.add_mutually_exclusive_group()
    check.add_argument("--check-db", type=Path, default=None,
                       help="Base SQLite cuyos artículos sirven para la paridad")
    check.add_argument("--check-run", type=Path, nargs=2, default=None, metavar=("PREDICCIONES", "TEXTOS"),
                       help="val_predictions.jsonl de la corrida y el .jsonl con los textos de su paquete")
    parser.add_argument("--tolerance", type=float, default=1e-4,
                        help="Diferencia máxima permitida en cada probabilidad (solo con 32 bits)")
    parser.add_argument("--threads", type=int, default=1,
                        help="Hilos de onnxruntime durante la paridad")
    args = parser.parse_args()

    import onnxruntime

    reference = IdeologyPredictor(args.artifact, device="cpu")
    meta = json.loads((args.artifact / ARTIFACT_META).read_text(encoding="utf-8"))

    args.out.mkdir(parents=True, exist_ok=True)
    files = export(reference, args.out, args.bits)
    shutil.copyfile(args.artifact / "encoder" / TOKENIZER, args.out / TOKENIZER)
    meta["onnx"] = {
        "file": ONNX_MODEL,
        "files": files,
        "weight_bits": args.bits,
        "output": "logits por ventana",
        "cls_id": reference._cls_id,
        "sep_id": reference._sep_id,
        "pad_id": reference._pad_id,
        "cls_at_end": reference._cls_at_end,
        "exported_from": args.artifact.name,
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "opset": OPSET,
        "torch": torch.__version__,
        "onnxruntime": onnxruntime.__version__,
    }
    (args.out / ARTIFACT_META).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    sizes = [(args.out / name).stat().st_size / 1e6 for name in files]
    print(f"{args.out}: {len(files)} archivos, {sum(sizes):.0f} MB, el mayor de {max(sizes):.0f} MB")

    if args.check_run:
        cases = run_cases(*args.check_run, meta["classes"])
        source = f"la corrida, en {args.check_run[0].name}"
    else:
        cases, source = reference_cases(reference, args.check_db)
    parity = check_parity(OnnxIdeologyPredictor(args.out, threads=args.threads), cases)
    tolerance = args.tolerance if args.bits == 32 else None
    parity |= {
        "source": source,
        "min_same_label": MIN_SAME_LABEL[args.bits],
        "tolerance": tolerance,
        "passed": parity["same_label"] >= MIN_SAME_LABEL[args.bits] * parity["texts"]
        and (tolerance is None or parity["max_abs_diff"] <= tolerance),
    }
    meta["onnx"]["parity"] = parity
    (args.out / ARTIFACT_META).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"Paridad con {source}: misma clase en {parity['same_label']} de {parity['texts']} textos, "
        f"misma respuesta a 4 decimales en {parity['same_response_4_decimals']}, "
        f"diferencia máxima {parity['max_abs_diff']:.2e}"
    )
    if not parity["passed"]:
        sys.exit("La paridad falló: no uses este artefacto")


if __name__ == "__main__":
    main()
