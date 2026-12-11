"""Respuesta del contrato a partir de las probabilidades del modelo.

Compartida por los dos predictores (PyTorch y ONNX) y sin dependencias, para
que los dos redondeen igual y se pueda probar sin el modelo.
"""

from __future__ import annotations

from src.core.schema import IDEOLOGY_CLASSES


def to_classify_response(probs: list[float], model_version: str) -> dict:
    """label + probabilidades en [0, 1] con 4 decimales que suman 1 + versión."""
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
    }
