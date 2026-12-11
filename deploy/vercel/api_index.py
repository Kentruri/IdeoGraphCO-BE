"""Función de Vercel del proyecto ideographco-api: src/api/app.py tal cual.

La base reducida (scripts/base_demo.py: sin textos completos) viaja dentro
del despliegue, que es de solo lectura. Se copia a /tmp al arrancar cada
instancia porque SQLite y el init_db de la app esperan poder abrirla para
escribir; lo que se escriba allí se pierde al apagarse la instancia. La mesa
no guarda nada, y las fichas de revisión responden 503 porque
DESK_EXPLANATION_MODE no está activo.

scripts/preparar_vercel.py copia este archivo como api/index.py.
"""

import os
import shutil
from pathlib import Path

_BUNDLED_DB = Path(__file__).resolve().parent.parent / "data" / "demo.db"
_RUNTIME_DB = Path("/tmp/ideographco-demo.db")

shutil.copyfile(_BUNDLED_DB, _RUNTIME_DB)
os.environ.setdefault("DATABASE_URL", f"sqlite:///{_RUNTIME_DB}")

from src.api.app import app  # noqa: E402,F401
