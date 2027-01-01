"""Respuesta del contrato a partir de las probabilidades del modelo.

Compartida por los dos predictores (PyTorch y ONNX) y sin dependencias, para
que los dos redondeen igual y se pueda probar sin el modelo.
"""

from __future__ import annotations

import math

from src.core.schema import CLASSES_WITH_NO_FRAME, IDEOLOGY_CLASSES, NO_FRAME_LABEL


def check_classes(classes: list[str], outputs: int | None = None) -> None:
    """Regla 3 del traspaso: las salidas del modelo son las del esquema, en su orden.

    Un desajuste no falla al clasificar, devuelve la clase equivocada, así que
    se verifica al cargar. Se admiten las ocho clases ideológicas o las mismas
    ocho con `sin_encuadre` al final. `outputs` es cuántas salidas tiene el
    modelo, si se sabe.
    """
    if classes not in (IDEOLOGY_CLASSES, CLASSES_WITH_NO_FRAME):
        raise ValueError(
            "El orden de clases del artefacto no coincide con src/core/schema.py: "
            f"{classes} != {CLASSES_WITH_NO_FRAME} (con o sin la última)"
        )
    if outputs is not None and outputs != len(classes):
        raise ValueError(f"El modelo tiene {outputs} salidas y el artefacto declara {len(classes)}")


def to_classify_response(probs: list[float], model_version: str) -> dict:
    """label + probabilidades en [0, 1] con 4 decimales que suman 1 + versión.

    `probs` trae las ocho clases o, con un modelo de nueve salidas, también
    `sin_encuadre` al final. Esa novena sale aparte y las ocho se reparten lo
    que queda, así que siguen sumando 1 y `label` siempre es una de ellas.
    """
    no_frame = None
    if len(probs) == len(CLASSES_WITH_NO_FRAME):
        *probs, ninth = probs
        no_frame = {"probability": round(ninth, 4), "predicted": ninth > max(probs)}
        total = math.fsum(probs)
        probs = [p / total for p in probs]

    best = max(range(len(probs)), key=lambda i: probs[i])
    probabilities = {cls: round(p, 4) for cls, p in zip(IDEOLOGY_CLASSES, probs, strict=True)}
    # El redondeo a 4 decimales puede dejar la suma en 0,9999 o 1,0001;
    # el residuo va a la clase ganadora para que sumen 1, como pide el
    # contrato (y como hace el mock).
    label = IDEOLOGY_CLASSES[best]
    residual = round(1.0 - sum(probabilities.values()), 4)
    probabilities[label] = round(probabilities[label] + residual, 4)
    return {
        "label": label,
        "probabilities": probabilities,
        "model_version": model_version,
        NO_FRAME_LABEL: no_frame,
    }
