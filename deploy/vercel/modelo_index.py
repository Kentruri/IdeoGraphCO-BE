"""Función de Vercel del proyecto ideographco-modelo: inference/api.py con ONNX.

El artefacto ONNX (inference/export_onnx.py) viaja en la carpeta modelo/ del
despliegue. Se carga al importar el módulo, una vez por instancia, sin
depender de que Vercel corra el lifespan de ASGI. Un hilo por defecto,
porque la función tiene 1 vCPU (IDEOGRAPH_THREADS lo cambia).

scripts/preparar_vercel.py copia este archivo como api/index.py.
"""

import os
from pathlib import Path

ARTIFACT = Path(__file__).resolve().parent.parent / "modelo"
os.environ.setdefault("IDEOGRAPH_ARTIFACT", str(ARTIFACT))
os.environ.setdefault("IDEOGRAPH_RUNTIME", "onnx")

from inference import api  # noqa: E402
from inference.predictor_onnx import OnnxIdeologyPredictor  # noqa: E402

if api._state["predictor"] is None:
    api._state["predictor"] = OnnxIdeologyPredictor(
        ARTIFACT, threads=int(os.environ.get("IDEOGRAPH_THREADS", "1"))
    )

app = api.app
