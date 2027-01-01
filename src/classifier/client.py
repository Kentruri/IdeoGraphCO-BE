"""Cliente del clasificador ideológico.

El modelo se entrena en el repo IdeoGraphCO y se sirve desde `inference/`
de este repo, como un servicio aparte (necesita PyTorch). Aquí solo se
consume, detrás de una interfaz para poder desarrollar sin el servicio
(modo mock).

Contrato del servicio (inference/api.py):
    POST {CLASSIFIER_API_URL}/classify
    body:     {"title": str, "text": str}
    respuesta: {"label": str, "probabilities": {clase: float x8}, "model_version": str,
                "sin_encuadre": {"probability": float, "predicted": bool} | null}

    GET {CLASSIFIER_API_URL}/health
    respuesta: {"status": "ok", "model_version": str}
"""

import hashlib
import logging
from dataclasses import dataclass
from typing import Protocol, TypedDict

import httpx

from src.config import Settings
from src.core.schema import IDEOLOGY_CLASSES, NO_FRAME_LABEL

logger = logging.getLogger(__name__)


class NoFrame(TypedDict):
    """Novena salida del modelo: qué tan probable es que el texto no tenga encuadre."""

    probability: float  # frente a las otras ocho, en [0, 1]
    predicted: bool  # True si es la más probable de las nueve


@dataclass
class ClassificationResult:
    label: str
    probabilities: dict[str, float]
    model_version: str
    # None con un modelo de ocho salidas.
    sin_encuadre: NoFrame | None = None


class ClassifierClient(Protocol):
    def classify(self, title: str, text: str) -> ClassificationResult | None:
        """Devuelve la clasificación o None si el servicio falló."""
        ...

    def current_model_version(self) -> str | None:
        """Versión del modelo que se está sirviendo, o None si no hay servicio."""
        ...


class MockClassifierClient:
    """Distribuciones deterministas de prueba (desarrollo sin el servicio real).

    Determinista: el mismo texto produce siempre la misma distribución, así
    las corridas repetidas del pipeline no 'cambian de opinión'. Trae también la
    novena salida (`sin_encuadre`), que gana en cerca de un texto de cada cuatro.
    """

    MODEL_VERSION = "mock-0.2.0"

    def current_model_version(self) -> str | None:
        return self.MODEL_VERSION

    def classify(self, title: str, text: str) -> ClassificationResult | None:
        digest = hashlib.sha256((title + text[:2000]).encode("utf-8")).digest()
        # 8 pesos pseudoaleatorios pero deterministas; softmax-normalizados
        raw = [1.0 + digest[i] / 32.0 for i in range(len(IDEOLOGY_CLASSES))]
        # Acentuar una clase dominante para que el mock se parezca a una
        # salida real (una clase ~35-50%, resto repartido)
        dominant = digest[8] % len(IDEOLOGY_CLASSES)
        raw[dominant] *= 3.0
        total = sum(raw)
        probabilities = {
            cls: round(weight / total, 4)
            for cls, weight in zip(IDEOLOGY_CLASSES, raw, strict=True)
        }
        # Corregir residuo de redondeo en la dominante para que sume 1.0
        residual = round(1.0 - sum(probabilities.values()), 4)
        dominant_cls = IDEOLOGY_CLASSES[dominant]
        probabilities[dominant_cls] = round(probabilities[dominant_cls] + residual, 4)
        label = max(probabilities, key=probabilities.get)
        no_frame = round(digest[9] / 255 * 0.35, 4)
        return ClassificationResult(
            label=label,
            probabilities=probabilities,
            model_version=self.MODEL_VERSION,
            sin_encuadre={
                "probability": no_frame,
                "predicted": no_frame > (1 - no_frame) * probabilities[label],
            },
        )


class HttpClassifierClient:
    """Cliente HTTP del servicio de inferencia real (IdeoGraphCO)."""

    def __init__(self, base_url: str, timeout_seconds: float = 30.0):
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds

    def current_model_version(self) -> str | None:
        try:
            response = httpx.get(f"{self._base_url}/health", timeout=self._timeout)
            response.raise_for_status()
            version = response.json().get("model_version")
        except (httpx.HTTPError, ValueError, AttributeError) as e:
            logger.warning("No se pudo consultar la versión del clasificador: %s", str(e)[:200])
            return None
        return version if isinstance(version, str) and version else None

    def classify(self, title: str, text: str) -> ClassificationResult | None:
        try:
            response = httpx.post(
                f"{self._base_url}/classify",
                json={"title": title, "text": text},
                timeout=self._timeout,
            )
            response.raise_for_status()
            data = response.json()
            probabilities = data["probabilities"]
            mismatch = set(IDEOLOGY_CLASSES) ^ set(probabilities)
            if mismatch:
                # Ni una menos ni una más: una novena clave aquí saldría por la
                # API y el FE solo sabe pintar ocho.
                logger.error("Respuesta del clasificador con clases que no cuadran: %s", mismatch)
                return None
            label = data.get("label")
            if label not in IDEOLOGY_CLASSES:
                # Un label nulo/desconocido rompería el contrato tipado del FE
                # y publicaría stories sin clasificación válida. Devolver None
                # deja el artículo en `pending` y se reintenta en la siguiente
                # corrida.
                logger.error("Respuesta del clasificador con label inválido: %r", label)
                return None
            no_frame = data.get(NO_FRAME_LABEL)
            if no_frame is not None and not _is_no_frame(no_frame):
                logger.error("Respuesta del clasificador con sin_encuadre inválido: %r", no_frame)
                return None
            return ClassificationResult(
                label=label,
                probabilities=probabilities,
                model_version=data.get("model_version", "unknown"),
                sin_encuadre=no_frame,
            )
        except (httpx.HTTPError, KeyError, ValueError) as e:
            logger.warning("Clasificador no disponible: %s", str(e)[:200])
            return None


def classify_synthesis(
    classifier: ClassifierClient, title: str, paragraphs: list[str]
) -> dict | None:
    """Clasifica una versión triangulada, como se guarda en `stories.synthesized_classification`."""
    result = classifier.classify(title, "\n\n".join(paragraphs))
    if result is None:
        return None
    return {
        "label": result.label,
        "probabilities": result.probabilities,
        "model_version": result.model_version,
        NO_FRAME_LABEL: result.sin_encuadre,
    }


def _is_no_frame(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    probability = value.get("probability")
    return (
        isinstance(probability, int | float)
        and not isinstance(probability, bool)
        and 0.0 <= probability <= 1.0
        and isinstance(value.get("predicted"), bool)
    )


class NullClassifierClient:
    """Modo 'off': no clasifica; los artículos quedan pending."""

    def current_model_version(self) -> str | None:
        return None

    def classify(self, title: str, text: str) -> ClassificationResult | None:
        return None


def get_classifier(settings: Settings) -> ClassifierClient:
    if settings.classifier_mode == "http":
        if not settings.classifier_api_url:
            raise ValueError("CLASSIFIER_MODE=http requiere CLASSIFIER_API_URL")
        return HttpClassifierClient(
            settings.classifier_api_url, settings.classifier_timeout_seconds
        )
    if settings.classifier_mode == "off":
        return NullClassifierClient()
    return MockClassifierClient()
