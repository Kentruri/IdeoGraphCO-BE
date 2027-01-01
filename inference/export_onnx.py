"""Exporta el artefacto del servicio a ONNX (fp32) y comprueba la paridad.

    python -m inference.export_onnx --artifact models/beto-cribado-s42 \\
        --out models/beto-cribado-s42-onnx --check-db data/ideographco.db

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

Los pesos son los mismos, sin cuantizar: la versión del modelo no cambia. La
paridad se mide contra `IdeologyPredictor` en CPU sobre los artículos de
--check-db (o unos textos de prueba): misma clase en todos y diferencia
máxima por debajo de --tolerance. Si falla, sale con código 1 y el artefacto
no se debe usar.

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
from datetime import UTC, datetime
from pathlib import Path

import torch

from inference.predictor import ARTIFACT_META, IdeologyPredictor
from inference.predictor_onnx import ONNX_MODEL, TOKENIZER, OnnxIdeologyPredictor
from src.core.schema import IDEOLOGY_CLASSES

OPSET = 18
# Vercel rechaza al subir cualquier archivo de más de 100 MB (plan Hobby).
SHARD_BYTES = 96_000_000
MAX_TENSOR_BYTES = 99_000_000
# Cada tensor empieza en un múltiplo de 64 KiB dentro de su archivo, por si
# onnxruntime decide mapearlo en memoria.
ALIGN = 64 * 1024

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


def export(predictor: IdeologyPredictor, out: Path) -> list[str]:
    """Escribe model.onnx y sus archivos de pesos en `out`; devuelve sus nombres."""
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
            external_data=False,
        )
        return save_sharded(single, out)


def save_sharded(single: Path, out: Path) -> list[str]:
    """Pasa los pesos de un ONNX de un solo archivo a archivos de menos de 100 MB."""
    import onnx

    for old in out.glob(f"{ONNX_MODEL}*"):
        old.unlink()
    model = onnx.load(str(single))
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
                "de menos de 100 MB, así que este modelo no se puede subir a Vercel"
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


def parity_texts(check_db: Path | None) -> tuple[list[tuple[str, str]], str]:
    if check_db is None:
        return _SAMPLE_TEXTS, "textos de prueba"
    db = sqlite3.connect(f"file:{check_db.resolve()}?mode=ro", uri=True)
    rows = db.execute("SELECT title, text FROM articles WHERE text != '' ORDER BY id").fetchall()
    db.close()
    return rows, check_db.name


def check_parity(
    reference: IdeologyPredictor, candidate: OnnxIdeologyPredictor, texts: list[tuple[str, str]]
) -> dict:
    same_label = same_response = 0
    max_diff = 0.0
    for title, text in texts:
        expected = reference.predict_proba(title, text)
        got = candidate.predict_proba(title, text)
        max_diff = max(max_diff, max(abs(a - b) for a, b in zip(expected, got, strict=True)))
        expected_label = max(range(len(expected)), key=lambda i: expected[i])
        same_label += expected_label == max(range(len(got)), key=lambda i: got[i])
        same_response += reference.classify(title, text) == candidate.classify(title, text)
    return {
        "texts": len(texts),
        "same_label": same_label,
        "same_response_4_decimals": same_response,
        "max_abs_diff": max_diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--artifact", type=Path, required=True,
                        help="Artefacto de PyTorch (salida de inference.export_checkpoint)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check-db", type=Path, default=None,
                        help="Base SQLite cuyos artículos sirven para la paridad")
    parser.add_argument("--tolerance", type=float, default=1e-4,
                        help="Diferencia máxima permitida en cada probabilidad")
    args = parser.parse_args()

    import onnxruntime

    reference = IdeologyPredictor(args.artifact, device="cpu")
    meta = json.loads((args.artifact / ARTIFACT_META).read_text(encoding="utf-8"))
    if meta["classes"] != IDEOLOGY_CLASSES:
        sys.exit("El orden de clases del artefacto no coincide con src/core/schema.py")

    args.out.mkdir(parents=True, exist_ok=True)
    files = export(reference, args.out)
    shutil.copyfile(args.artifact / "encoder" / TOKENIZER, args.out / TOKENIZER)
    meta["onnx"] = {
        "file": ONNX_MODEL,
        "files": files,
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

    texts, source = parity_texts(args.check_db)
    candidate = OnnxIdeologyPredictor(args.out, threads=1)
    parity = check_parity(reference, candidate, texts)
    parity["source"] = source
    parity["tolerance"] = args.tolerance
    meta["onnx"]["parity"] = parity
    (args.out / ARTIFACT_META).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    sizes = [(args.out / name).stat().st_size / 1e6 for name in files]
    print(f"{args.out}: {len(files)} archivos, {sum(sizes):.0f} MB, el mayor de {max(sizes):.0f} MB")
    print(
        f"Paridad con PyTorch en {parity['texts']} textos ({source}): "
        f"misma clase {parity['same_label']}, misma respuesta a 4 decimales "
        f"{parity['same_response_4_decimals']}, diferencia máxima {parity['max_abs_diff']:.2e}"
    )
    if parity["same_label"] != parity["texts"] or parity["max_abs_diff"] > args.tolerance:
        sys.exit("La paridad falló: no uses este artefacto")


if __name__ == "__main__":
    main()
