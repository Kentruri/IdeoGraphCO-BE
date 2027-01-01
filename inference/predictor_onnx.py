"""Predictor sin PyTorch: el mismo checkpoint exportado a ONNX (fp32).

Sirve el modelo donde PyTorch no cabe, como una función de Vercel. Repite el
forward de `inference/predictor.py`:

    titular limpio + cuerpo → ventanas (troceo del artefacto)
        → logits de cada ventana (encoder + [CLS] + capa lineal, en el ONNX)
        → promedio de los logits → softmax

Promediar los logits da lo mismo que pasar por la capa lineal el promedio de
los [CLS], porque la capa es lineal: W·mean(x) + b = mean(W·x + b). Cada
ventana va sola, así que el pico de memoria no crece con el largo del
artículo (0,7 GB con 16 ventanas; en un solo lote eran 2,5 GB).

El artefacto lo escribe `python -m inference.export_onnx`, que comprueba la
paridad con el predictor de PyTorch antes de darlo por bueno.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from inference.chunking import STRATEGIES, chunk_token_ids
from inference.model_input import build_model_input
from inference.result import to_classify_response
from src.core.schema import IDEOLOGY_CLASSES

ARTIFACT_META = "ideographco.json"
ONNX_MODEL = "model.onnx"
TOKENIZER = "tokenizer.json"


class OnnxIdeologyPredictor:
    """Artefacto ONNX → clase predicha + distribución de las 8 clases."""

    def __init__(self, artifact_dir: str | Path, threads: int | None = None) -> None:
        # Imports diferidos: ni el CI ni la API de lectura instalan onnxruntime.
        import onnxruntime as ort
        from tokenizers import Tokenizer

        artifact_dir = Path(artifact_dir)
        meta = json.loads((artifact_dir / ARTIFACT_META).read_text(encoding="utf-8"))
        tokenizer = Tokenizer.from_file(str(artifact_dir / TOKENIZER))
        options = ort.SessionOptions()
        # En una función con 1 vCPU, onnxruntime ve los núcleos de la máquina
        # y no la cuota; fijar los hilos evita que compitan entre sí.
        if threads:
            options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(artifact_dir / ONNX_MODEL), options, providers=["CPUExecutionProvider"]
        )
        self._setup(meta, tokenizer, session)

    @classmethod
    def from_components(cls, meta: dict, tokenizer, session) -> OnnxIdeologyPredictor:
        """Arma el predictor con piezas ya cargadas (para pruebas)."""
        predictor = cls.__new__(cls)
        predictor._setup(meta, tokenizer, session)
        return predictor

    def _setup(self, meta: dict, tokenizer, session) -> None:
        # Regla 3 del traspaso: un desajuste de orden no falla, devuelve la
        # clase equivocada, así que se verifica al cargar.
        if meta["classes"] != IDEOLOGY_CLASSES:
            raise ValueError(
                "El orden de clases del artefacto no coincide con src/core/schema.py: "
                f"{meta['classes']} != {IDEOLOGY_CLASSES}"
            )
        onnx_meta = meta.get("onnx")
        if not onnx_meta:
            raise ValueError(
                "El artefacto no es ONNX: ideographco.json no tiene la sección 'onnx' "
                "(se escribe con python -m inference.export_onnx)"
            )
        chunking = meta["chunking"]
        self.chunk_size = int(chunking["chunk_size"])
        self.chunk_stride = int(chunking["chunk_stride"])
        self.max_chunks = int(chunking["max_chunks"])
        self.strategy = chunking["strategy"]
        if self.strategy not in STRATEGIES:
            raise ValueError(f"Estrategia de troceo desconocida: {self.strategy!r}")
        self.model_version: str = meta["model_version"]

        # Los mismos ids especiales que usó el predictor de PyTorch al exportar.
        self._cls_id = int(onnx_meta["cls_id"])
        self._sep_id = int(onnx_meta["sep_id"])
        self._cls_at_end = bool(onnx_meta["cls_at_end"])

        # El tokenizer.json puede traer truncado o relleno configurados: el
        # troceo necesita el texto entero y sin relleno.
        tokenizer.no_truncation()
        tokenizer.no_padding()
        self.tokenizer = tokenizer
        self.session = session

    def _windows(self, text: str) -> list[list[int]]:
        full_ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        chunks = chunk_token_ids(
            full_ids, self.chunk_size, self.chunk_stride, self.max_chunks, self.strategy
        )
        if self._cls_at_end:  # XLNet: <cls> al final
            seqs = [list(c) + [self._sep_id, self._cls_id] for c in chunks]
        else:
            seqs = [[self._cls_id] + list(c) + [self._sep_id] for c in chunks]
        return [s[: self.chunk_size] for s in seqs]

    def _window_logits(self, seq: list[int]) -> list[float]:
        import numpy as np

        input_ids = np.asarray([seq], dtype=np.int64)
        outputs = self.session.run(
            None, {"input_ids": input_ids, "attention_mask": np.ones_like(input_ids)}
        )
        return [float(x) for x in outputs[0][0]]

    def predict_proba(self, title: str | None, text: str) -> list[float]:
        """Probabilidades de las 8 clases, en el orden de IDEOLOGY_CLASSES."""
        logits = [self._window_logits(seq) for seq in self._windows(build_model_input(title, text))]
        doc = [math.fsum(window[k] for window in logits) / len(logits) for k in range(len(logits[0]))]
        top = max(doc)
        exp = [math.exp(z - top) for z in doc]
        total = math.fsum(exp)
        return [e / total for e in exp]

    def classify(self, title: str | None, text: str) -> dict:
        """Respuesta del contrato: label + probabilidades en [0, 1] + versión."""
        return to_classify_response(self.predict_proba(title, text), self.model_version)
