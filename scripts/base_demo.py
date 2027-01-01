"""Copia reducida de la base para el despliegue público: sin textos completos.

    python scripts/base_demo.py --origen data/ideographco.db --destino build/demo.db --verificar

La API pública solo sirve titular, subtítulo, extracto (snippet), enlace,
foto, clasificación, explicación y versión triangulada (CONTRACT.md). La
copia deja fuera lo que nunca se publica:

- `articles.text`, el texto completo de cada medio, queda vacío;
- `articles.explanation_support`, la lectura interna del LLM, queda en null;
- `skipped_urls` y `explanation_reviews` se vacían.

El esquema se completa con el de este código (tablas y columnas nullable que
falten), así la API no tiene que tocar la base al arrancar.

Con --verificar compara lo que sirve la API con la base original y con la
copia (todas las páginas del listado, varios filtros y el detalle de cada
historia publicada): debe ser idéntico, o sale con código 1.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from src.core.schema import CLASSES_WITH_NO_FRAME, SOURCE_CATEGORIES  # noqa: E402

LIST_PAGE_SIZE = 50  # el máximo de la API: menos páginas que recorrer


def build_demo_db(origen: Path, destino: Path) -> dict[str, int]:
    """Escribe la copia reducida en `destino` y devuelve los conteos que quedaron."""
    from src.db import models  # noqa: F401 (registra las tablas en Base)
    from src.db.session import Base, _add_missing_nullable_columns

    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.unlink(missing_ok=True)
    source = sqlite3.connect(f"file:{origen.resolve()}?mode=ro", uri=True)
    target = sqlite3.connect(destino)
    source.backup(target)  # copia consistente aunque la base esté abierta
    source.close()
    target.close()

    engine = create_engine(f"sqlite:///{destino}")
    Base.metadata.create_all(bind=engine)
    _add_missing_nullable_columns(engine)
    engine.dispose()

    target = sqlite3.connect(destino)
    with target:
        target.execute("UPDATE articles SET text = ''")
        target.execute("UPDATE articles SET explanation_support = NULL")
        target.execute("DELETE FROM skipped_urls")
        target.execute("DELETE FROM explanation_reviews")
    target.execute("PRAGMA journal_mode=DELETE")
    target.execute("VACUUM")
    counts = {
        "stories": target.execute("SELECT count(*) FROM stories").fetchone()[0],
        "publicadas": target.execute(
            "SELECT count(*) FROM stories WHERE status = 'published'"
        ).fetchone()[0],
        "articles": target.execute("SELECT count(*) FROM articles").fetchone()[0],
        "con_texto": target.execute("SELECT count(*) FROM articles WHERE text != ''").fetchone()[0],
    }
    target.close()
    return counts


def _list_queries() -> list[dict]:
    queries: list[dict] = [{}]
    queries += [{"source_category": category} for category in SOURCE_CATEGORIES]
    queries += [{"ideology": [label]} for label in CLASSES_WITH_NO_FRAME]
    queries += [{"q": term} for term in ("petro", "congreso", "paz", "elecciones", "xyz-sin-resultados")]
    queries += [{"published_from": "2026-11-01"}, {"published_to": "2026-10-31"}]
    return queries


def api_snapshot(db_path: Path) -> dict[str, object]:
    """Lo que la API sirve con esta base: listados con filtros y cada detalle."""
    from src.api.routes.stories import list_stories, story_detail

    engine = create_engine(f"sqlite:///file:{db_path.resolve()}?mode=ro&uri=true")
    snapshot: dict[str, object] = {}
    slugs: set[str] = set()
    with Session(engine) as session:
        for query in _list_queries():
            page = 1
            while True:
                result = list_stories(
                    db=session,
                    page=page,
                    page_size=LIST_PAGE_SIZE,
                    source_category=query.get("source_category"),
                    ideology=query.get("ideology"),
                    published_from=query.get("published_from"),
                    published_to=query.get("published_to"),
                    q=query.get("q"),
                ).model_dump(mode="json")
                snapshot[f"stories {sorted(query.items())} p{page}"] = result
                slugs.update(item["slug"] for item in result["items"])
                if page >= result["total_pages"]:
                    break
                page += 1
        for slug in sorted(slugs):
            snapshot[f"detail {slug}"] = story_detail(slug, db=session).model_dump(mode="json")
    engine.dispose()
    return snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--origen", type=Path, required=True)
    parser.add_argument("--destino", type=Path, required=True)
    parser.add_argument("--verificar", action="store_true",
                        help="Comparar lo que sirve la API con la base original y con la copia")
    args = parser.parse_args()

    counts = build_demo_db(args.origen, args.destino)
    size_kb = args.destino.stat().st_size / 1024
    print(f"{args.destino}: {size_kb:.0f} KB, {counts}")
    if counts["con_texto"]:
        sys.exit("Quedaron artículos con texto completo")

    if args.verificar:
        original, demo = api_snapshot(args.origen), api_snapshot(args.destino)
        details = sum(key.startswith("detail ") for key in original)
        if original != demo:
            differing = [key for key in original if original.get(key) != demo.get(key)]
            sys.exit(f"La API cambia con la copia en {len(differing)} respuestas, p. ej. {differing[:3]}")
        print(f"Verificado: {len(original)} respuestas idénticas ({details} detalles)")


if __name__ == "__main__":
    main()
