"""Qué clasificación explica cada texto guardado, y si sigue vigente.

Módulo liviano (sin LLM ni subprocesos) porque también lo usa el adaptador de
la API.

Cada explicación se escribe para UNA clasificación: la clase predicha, la
segunda si pesaba lo bastante para cubrirla, y la versión del modelo. Si el
artículo se reclasifica con otro modelo o cambia de clase, el texto guardado ya
no habla de lo que muestra la interfaz: la API deja de servirlo y
`scripts/explicar.py` lo vuelve a generar.

Si ganó la novena salida (`sin_encuadre`), el modelo no le asignó ninguna clase
al texto: no hay nada que explicar.
"""

from src.core.schema import ARTICLE_CLASSIFICATION_DONE, NO_FRAME_LABEL
from src.db.models import Article


def output_shares(probabilities: dict[str, float], no_frame: dict | None) -> dict[str, float]:
    """El reparto que muestra la web: con la novena salida, las nueve suman 1."""
    if no_frame is None:
        return dict(probabilities)
    rest = 1 - no_frame["probability"]
    shares = {name: rest * probability for name, probability in probabilities.items()}
    return {**shares, NO_FRAME_LABEL: no_frame["probability"]}


def predicts_no_frame(no_frame: dict | None) -> bool:
    return bool(no_frame and no_frame["predicted"])


def classes_to_explain(
    label: str, shares: dict[str, float], second_min_probability: float
) -> tuple[str, str | None]:
    """La clase predicha y, si lo que muestra la web llega al umbral, la segunda."""
    others = sorted(
        (
            (share, name)
            for name, share in shares.items()
            if name not in (label, NO_FRAME_LABEL)
        ),
        key=lambda item: (-item[0], item[1]),
    )
    if not others or others[0][0] < second_min_probability:
        return label, None
    return label, others[0][1]


def is_classified(article: Article) -> bool:
    return (
        article.classification_status == ARTICLE_CLASSIFICATION_DONE
        and bool(article.classification_label)
        and bool(article.classification_probabilities)
    )


def has_class_to_explain(article: Article) -> bool:
    return is_classified(article) and not predicts_no_frame(article.classification_sin_encuadre)


def basis_for(article: Article, second_min_probability: float) -> dict | None:
    """La clasificación que explicaría un texto escrito hoy para el artículo."""
    if not has_class_to_explain(article):
        return None
    label, second = classes_to_explain(
        article.classification_label,
        output_shares(article.classification_probabilities, article.classification_sin_encuadre),
        second_min_probability,
    )
    return {
        "label": label,
        "second": second,
        "model_version": article.classification_model_version,
    }


def is_current(article: Article) -> bool:
    """True si el texto guardado explica la clasificación vigente del artículo.

    Se compara la clase y la versión del modelo, no el umbral de la segunda
    clase: si el umbral cambia en la configuración, las explicaciones ya
    escritas se siguen sirviendo y `scripts/explicar.py --force` las rehace.
    """
    basis = article.explanation_basis
    return (
        has_class_to_explain(article)
        and bool(article.explanation_text)
        and article.explanation_generated_at is not None
        and isinstance(basis, dict)
        and basis.get("label") == article.classification_label
        and basis.get("model_version") == article.classification_model_version
    )
