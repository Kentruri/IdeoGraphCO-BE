# IdeoGraphCO-BE

Backend del prototipo de la tesis **IdeoGraphCO**: ingesta recurrente de
noticias políticas colombianas, clasificación ideológica al guardar (vía el
servicio del repo IdeoGraphCO) y API REST de lectura para IdeoGraphCO-FE.

Contrato de datos con el frontend: [CONTRACT.md](CONTRACT.md).

## Arquitectura (100% free tier)

```
GitHub Actions (cron cada 6h + botón manual "Run workflow")
        │  scripts/ingest.py
        ▼
Ingesta: RSS/sitemaps de medios CO → trafilatura → limpieza → filtro
politicidad (Gemini) → clasificador (servicio inference/) → Postgres
        │
        ▼
Supabase Postgres (stories + articles)
        ▲
        │  solo lectura
FastAPI (Hugging Face Spaces) ──► IdeoGraphCO-FE (Next.js)
```

- **stories**: la unidad navegable (agrupa 1..5 artículos de medios
  distintos sobre el mismo hecho; con ≥3 guarda la versión triangulada que
  redacta el LLM y su clasificación).
- **articles**: cada artículo real de un medio, con su **propia**
  clasificación (label + distribución softmax de 8 clases + model_version y,
  con el clasificador final, la novena salida `sin_encuadre`).
- El texto completo de los artículos es **solo interno** (clasificación /
  síntesis); la API pública expone título + snippet + link al medio.

## Correr local

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # defaults: SQLite + clasificador mock

# Ingesta de prueba (2 artículos de una fuente, sin filtro LLM)
python scripts/ingest.py --sources lasillavacia --max-per-source 2 --no-filter

# API
uvicorn src.api.app:app --reload --port 8000
# → http://localhost:8000/api/v1/stories  ·  /docs para el swagger

# Tests y lint
pytest && ruff check src tests scripts inference
```

## Pipeline de ingesta

`scripts/ingest.py` (el mismo que corre el cron):

1. **Descubrimiento** por fuente (catálogo de 83 medios en 7 categorías,
   portado del repo IdeoGraphCO): RSS primero (newest-first), sitemap como
   respaldo. Respeta `robots.txt` y rota User-Agent con delays adaptativos.
2. **Dedup idempotente**: por URL (`articles.url` UNIQUE) y por hash de
   contenido (cables de agencia republicados). Re-correr el cron no duplica.
3. **Extracción** con trafilatura + limpieza regex (CTAs, paywalls, firmas).
   Si una fuente acumula 5 extracciones fallidas seguidas (HTML vacío,
   protección anti-bots), la corrida pasa a la siguiente fuente.
4. **Filtro de politicidad** (Gemini free tier, con escalado automático
   flash-lite → flash). Sin `GEMINI_API_KEY` se salta.
5. **Clasificación ideológica** llamando al servicio externo
   (`CLASSIFIER_MODE=http`) o al mock determinista (`mock`, default). Si el
   servicio falla, el artículo queda `pending` y se reintenta en la
   siguiente corrida; la story no se publica hasta clasificar.
6. **Persistencia**: cada artículo crea su story de fuente única; la
   triangulación (abajo) las reúne después.
7. **Explicación de la clasificación** (opcional): con
   `EXPLANATION_MODE=claude_cli`, al final de la corrida un LLM escribe la
   explicación de cada noticia nueva (ver abajo). Por defecto (`off`) no se
   hace y quedan para `scripts/explicar.py`.

## Triangulación (Fases 2 y 3)

Corre sola al final de cada ingesta (`scripts/ingest.py`, también en el
cron) y se puede lanzar aparte con `scripts/triangular.py`:

0. **Buscar coberturas** (`src/triangulation/search.py`): para las noticias
   recientes que aún no reúnen 3 medios, compara su titular con las
   candidatas de los RSS y mapas de sitio de todo el catálogo (titular del
   RSS o palabras del slug, sin descargar), con coseno ≥ 0,3, al menos 2
   palabras en común, otro medio y ±72 h. Solo las que coinciden se
   descargan y pasan por la ingesta normal (`ingest_urls`: robots, filtro de
   politicidad y clasificación). Así la triangulación no depende de que dos
   medios coincidan por azar en las últimas notas que trae la ingesta.
1. **Agrupar** (`src/triangulation/clustering.py`): TF-IDF de titular (doble
   peso) + subtítulo + entradilla (900 caracteres), coseno ≥ 0,25, ventana de
   48 h, un artículo por medio, máximo 5, enlace medio para no encadenar
   hechos distintos. Solo se fusionan grupos de ≥3 medios (un par suelto del
   mismo tema no prueba que sea el mismo hecho). Los grupos existentes solo
   crecen. La story destino es
   la del primer medio en reportar, que sigue siendo la noticia clasificada.
2. **Sintetizar** (`src/triangulation/synthesis.py`, Gemini 2.5 Flash): con
   ≥3 medios, el LLM primero confirma qué fuentes tratan del mismo hecho
   (`same_event_sources`) y redacta solo con esas: hechos de las fuentes,
   atribución por medio, versiones contradictorias lado a lado, sin
   adjetivos valorativos. Las fuentes que no confirme vuelven a su propia
   story. Respuestas cortas o sin la noticia original se descartan y se
   reintentan en la corrida siguiente.
3. **Clasificar la síntesis** con el mismo modelo
   (`stories.synthesized_classification`) para mostrarla junto a la
   original, sin afirmar que sea "menos sesgada".

```bash
python scripts/triangular.py --dry-run        # coincidencias y grupos, sin tocar la BD
python scripts/triangular.py --no-search      # solo con lo que ya está en la BD
python scripts/triangular.py --no-synthesis   # buscar y agrupar, sin LLM
python scripts/ingest.py --no-triangulation   # ingesta sin triangular
```

Sin `GEMINI_API_KEY` busca y agrupa, pero no filtra lo descargado ni sintetiza.

## Endpoints

| Ruta | Descripción |
|---|---|
| `GET /api/v1/stories?page&page_size&source_category&ideology&published_from&published_to&q` | Listado paginado (solo publicadas), con filtros opcionales (ver `CONTRACT.md`) |
| `GET /api/v1/stories/{slug}` | Detalle: representativo + `explanation` (nullable) + `synthesized` (nullable) + `sources[]` |
| `GET /api/v1/health` | Health check |
| `POST /api/v1/classify` | Mesa de redacción: clasifica sin guardar. Con `GEMINI_API_KEY` pasa antes por el filtro de politicidad (422 `not_political` si no es del dominio); sin ella, confía en el usuario |
| `POST /api/v1/explain` | Mesa de redacción: clasifica y transmite la explicación en vivo (SSE), sin guardar. Solo con `DESK_EXPLANATION_MODE=claude_cli` (si no, 503) |
| `POST /api/v1/explanation-reviews` | Guarda la ficha de revisión de una explicación en vivo. Misma condición que `/explain` |

## Despliegue gratuito

1. **Supabase**: crear proyecto → copiar la URL del *Session Pooler* como
   `postgresql+psycopg://…` → secret `DATABASE_URL` del repo.
2. **GitHub Actions**: el workflow [ingest.yml](.github/workflows/ingest.yml)
   ya trae el cron cada 6h y el trigger manual (pestaña Actions → *Ingesta
   de noticias* → *Run workflow*). Secrets: `DATABASE_URL`, `GEMINI_API_KEY`.
3. **API en Hugging Face Spaces** (Docker Space con
   `uvicorn src.api.app:app --host 0.0.0.0 --port 7860`), env
   `DATABASE_URL` + `CORS_ORIGINS` con el dominio del FE. `GEMINI_API_KEY`
   es opcional: activa el filtro de politicidad de la mesa de redacción.
4. Servicio de inferencia (sección siguiente) en otro host con PyTorch;
   la ingesta lo usa con `CLASSIFIER_MODE=http` y `CLASSIFIER_API_URL`.

## Servicio de inferencia

`inference/` sirve el clasificador entrenado en el repo IdeoGraphCO. Va
aparte de la API de lectura porque necesita PyTorch (`inference/requirements.txt`,
con las mismas versiones del entrenamiento).

```bash
# 1. Exportar el checkpoint de Lightning a un artefacto autodescrito (~420 MB)
python -m inference.export_checkpoint \
    --checkpoint ../IdeoGraphCO/logs/checkpoints/cribado/beto__seed42/best.ckpt \
    --metrics ../IdeoGraphCO/logs/benchmark/cribado/beto__seed42/metrics.json \
    --model-version beto-cribado-s42 --no-strips-boilerplate --out models/beto-cribado-s42

# 2. Levantar el servicio
IDEOGRAPH_ARTIFACT=models/beto-cribado-s42 uvicorn inference.api:app --port 8080

# 3. Ingestar clasificando con el modelo real
CLASSIFIER_MODE=http CLASSIFIER_API_URL=http://localhost:8080 \
    python scripts/ingest.py --sources lasillavacia --max-per-source 2 --no-filter
```

El artefacto guarda el troceo y el orden de clases del checkpoint, y el
predictor verifica el orden contra `src/core/schema.py` al cargar
(reglas 1 y 3 de `docs/traspaso-inferencia-BE.md` en IdeoGraphCO). La
entrada se compone con `inference/model_input.py`, copia literal de la del
entrenamiento (regla 2). `models/` no se versiona.

- **Limpieza de plantillas.** Los modelos entrenados desde diciembre de 2026
  vieron los textos sin la plantilla de cada medio («Lea también: …», avisos,
  listas de otras notas). El servicio repite esa limpieza
  (`inference/outlet_templates.py`) solo si el artefacto lo dice, con
  `--strips-boilerplate` al exportar. `beto-cribado-s42` se entrenó sin ella.
- **Novena salida.** El clasificador final reconoce además los textos sin
  encuadre ideológico. El servicio la manda aparte, en `sin_encuadre`, y las
  ocho probabilidades siguen sumando 1 (ver `CONTRACT.md`). Con un modelo de
  ocho salidas va en `null`.

**Modelo provisional:** `beto-cribado-s42` es BETO del cribado (una
semilla, 5.000 artículos de entrenamiento, F1 Macro de validación 0,752).
Sirve para construir el prototipo; se reemplaza exportando el modelo
seleccionado del benchmark oficial con otra `--model-version`.

### Cambiar de modelo y reclasificar lo guardado

Cada artículo guarda la `model_version` que emitió su clasificación, y la
ingesta solo clasifica artículos nuevos o pendientes. Al cambiar de modelo,
lo ya guardado se pone al día con `scripts/reclasificar.py`:

```bash
# 1. Exportar el modelo elegido con una versión NUEVA (es lo que distingue
#    lo viejo de lo nuevo; nunca reutilizar una --model-version)
python -m inference.export_checkpoint \
    --checkpoint ../IdeoGraphCO/logs/checkpoints/<experimento>/<modelo>/best.ckpt \
    --metrics ../IdeoGraphCO/logs/benchmark/<experimento>/<modelo>/metrics.json \
    --model-version <modelo-final> --strips-boilerplate --out models/<modelo-final>

# 2. Servirlo (reiniciar el servicio con el artefacto nuevo)
IDEOGRAPH_ARTIFACT=models/<modelo-final> uvicorn inference.api:app --port 8080

# 3. Contar cuánto hay que reclasificar (no llama al modelo ni cambia nada)
CLASSIFIER_MODE=http CLASSIFIER_API_URL=http://localhost:8080 \
    python scripts/reclasificar.py --dry-run

# 4. Reclasificar
CLASSIFIER_MODE=http CLASSIFIER_API_URL=http://localhost:8080 \
    python scripts/reclasificar.py
```

El comando le pregunta al servicio su versión (`GET /health`), toma los
artículos clasificados con cualquier otra y los vuelve a clasificar con el
mismo cliente de la ingesta, guardando clase, distribución y versión nueva.
Las stories publicadas muestran de inmediato la clasificación nueva de su
representativo. Al final informa cuántos cambiaron de clase y entre cuáles.

- **Por lotes y retomable**: guarda cada lote (`--batch-size`, 50 por
  defecto); si se corta, al volver a correrlo sigue con lo que falta.
  `--limit N` reparte el trabajo en varias corridas.
- **Fallos**: si el servicio no responde para un artículo, este conserva su
  clasificación anterior (la story sigue publicada) y queda para la próxima
  corrida; con 3 fallos seguidos se detiene. Si el servicio cambia de modelo
  a mitad de corrida, también se detiene sin mezclar versiones.
- **Pendientes**: los artículos sin clasificar no los toca; los reintenta la
  ingesta.
- Sale con código 1 si se detuvo o quedaron fallos, y 0 si terminó.

Con el mock (`CLASSIFIER_MODE=mock`, versión `mock-0.2.0`) se puede probar
sin el servicio: reclasifica todo lo que no esté en `mock-0.2.0`.

Después de reclasificar hay que correr `scripts/explicar.py`: la API no sirve
una explicación escrita para otra clasificación (ver la sección siguiente).

## Explicación de la clasificación

El detalle de cada noticia trae `explanation`: un párrafo de 3 o 4 frases que
dice qué elementos del texto corresponden a la clase predicha y, si la segunda
clase llega al 20 % (`EXPLANATION_SECOND_MIN_PROBABILITY`), también a esa
(`src/explanation`). Lo redacta un LLM a partir del titular y el texto que leyó
el clasificador, la distribución que devolvió y el codebook de las ocho clases
(`src/explanation/codebook.py`, copia del de IdeoGraphCO con una prueba de
paridad).

**No es el razonamiento del clasificador**: BETO no se explica a sí mismo y el
LLM no sabe qué miró. La API la entrega con un `disclaimer` que lo dice y el FE
lo muestra siempre. El prompt pide lenguaje neutral (encuadre del texto, sin
juicios sobre la veracidad, el medio o los periodistas), decir que el texto
apoya poco la clase cuando es así, parafrasear y no llamar «confianza» a la
probabilidad. Lo que se puede comprobar con código se valida antes de guardar:
largo, porcentajes, la palabra «confianza», razonamientos atribuidos al
modelo, citas de más de 8 palabras, frases de 12 palabras copiadas de la nota
y que nombre las clases que explica. Una respuesta que no cumple se pide otra
vez una sola vez, diciendo qué regla falló.

El LLM es Claude por `claude -p` (Claude Code en modo no interactivo, con la
suscripción del usuario): sin herramientas, con su propio system prompt, en
`--safe-mode` (sin CLAUDE.md, hooks ni MCP) y desde una carpeta temporal
vacía. Cada llamada gasta cuota de la suscripción: en el piloto, con
`claude-opus-5-5`, unos 0,17 USD por noticia a precio de API (la mayor parte
es razonamiento del modelo).

`EXPLANATION_MODEL` lleva el id completo (`claude-opus-5-5`) y no un alias,
porque el alias depende de la versión del CLI: en la 2.1.270, `opus` es
todavía `claude-opus-5`, y `claude-opus-5-5` pide la 2.1.280 o más nueva
(`claude update`). `CLAUDE_BIN` permite usar otro binario de `claude`.

```bash
# Cuántas faltan (no llama al LLM)
python scripts/explicar.py --dry-run

# Piloto: una noticia o las 3 primeras, mostrando el texto
python scripts/explicar.py --slug <slug-de-la-story> --show
python scripts/explicar.py --limit 3 --show

# Todas las que faltan, 3 llamadas en paralelo
python scripts/explicar.py --concurrency 3
```

- **Una vez por clasificación**: cada artículo guarda su explicación, el LLM
  que la escribió y para qué clasificación (`explanation_basis`: clase,
  segunda clase, versión del modelo y versión de los prompts). Volver a correr el comando solo hace
  las que faltan: las nuevas y las de artículos reclasificados, que la API
  deja en `null` hasta rehacerlas. `--force` las rehace todas.
- **Primero lo visible**: empieza por el representativo de cada story
  publicada, de lo más reciente a lo más antiguo; después las demás fuentes.
- **Fallos**: un artículo que falla queda sin explicación y se reintenta en la
  próxima corrida. Si Claude avisa de límite de uso o falta de sesión, o
  fallan 3 seguidos, se detiene. Al final informa las llamadas hechas y su
  costo equivalente a precio de API.
- **Ingestas nuevas**: con `EXPLANATION_MODE=claude_cli` en `.env`,
  `scripts/ingest.py` explica al terminar lo que trajo (se salta con
  `--no-explanations`). El cron de GitHub Actions no tiene `claude`, así que
  allí queda en `off` y se rellenan después con `scripts/explicar.py`.
- `explanation_support` guarda, por clase explicada, cuánto apoya el texto esa
  clase según el LLM (alto, medio o bajo). No se publica en la API: sirve para
  revisar las explicaciones con apoyo bajo. No es una validación del
  clasificador.

## Explicación en vivo en la mesa de redacción

La mesa de redacción (`POST /api/v1/classify`) devuelve la clase y la
distribución al instante. Con `DESK_EXPLANATION_MODE=claude_cli`, además puede
pedir la explicación de esa clasificación y verla mientras se escribe:
`POST /api/v1/explain` recibe el mismo cuerpo, clasifica el texto por su cuenta
y transmite la explicación por Server-Sent Events (contrato en `CONTRACT.md`).
No guarda nada.

- **El mismo LLM que en lotes**: `claude -p` con la suscripción del usuario,
  los mismos prompts y la misma validación de `src/explanation`, ahora con
  `--output-format stream-json --include-partial-messages`
  (`src/explanation/stream.py`). Con `--json-schema`, `claude -p` entrega la
  salida estructurada como una llamada a la herramienta `StructuredOutput`
  cuyo JSON llega a trozos; el BE decodifica de ese JSON parcial el valor de
  `explanation` y lo manda en eventos `delta`.
- **Validada antes de mostrarla como final**: el evento `explanation` sale solo
  si la respuesta pasa `parse_explanation`. Si rompe una regla, llega `retry`
  con la regla, la mesa borra el borrador y `claude -p` lo intenta otra vez.
- **Una a la vez y sin gastar de más**: un segundo pedido simultáneo recibe
  `error` `busy` (el turno es por proceso: corre el BE con un solo worker de
  uvicorn). Si el cliente corta la conexión (botón Detener o pestaña cerrada),
  el BE mata el grupo de procesos de `claude -p` al terminar la respuesta y
  suelta el turno; lo hace una dependencia de FastAPI (`desk_turn`), porque
  FastAPI no cierra el generador del endpoint cuando el cliente se va.
- **Configuración**: `DESK_EXPLANATION_MODEL` (vacío = `EXPLANATION_MODEL`),
  `CLAUDE_BIN`, `EXPLANATION_EFFORT` y `EXPLANATION_TIMEOUT_SECONDS`. Con
  `claude-opus-5-5`, cada explicación tarda de 20 a 60 s y gasta unos 0,17 USD
  de cuota a precio de API. `GET /api/v1/health` dice si está activa
  (`desk_explanations`), y la mesa solo ofrece el botón en ese caso.

```bash
DESK_EXPLANATION_MODE=claude_cli CLASSIFIER_MODE=http CLASSIFIER_API_URL=http://localhost:8080 \
    uvicorn src.api.app:app --port 8000
```

### Ficha de revisión

Cuando la explicación termina, la mesa llena una ficha con su salida
estructurada: el apoyo que la IA le da a cada clase (alto, medio o bajo) y el
párrafo, los dos editables. Quien revisa dice si la explicación se ajusta al
texto y si el lenguaje es neutral, y la guarda con
`POST /api/v1/explanation-reviews` en la tabla `explanation_reviews`. Sirve
para revisar a mano la calidad de las explicaciones: la neutralidad del tono
no se puede comprobar con código.

La ficha se valida dos veces: en el FE con Zod antes de enviarla, y aquí con
Pydantic (`ExplanationReviewRequestDTO`). Es lo único de la mesa que guarda el
texto pegado, y solo cuando alguien guarda la ficha.

### Versión de los prompts

`EXPLANATION_PROMPT_VERSION` (`src/explanation/prompts.py`) se guarda con cada
explicación (en `explanation_basis`) y con cada ficha, y la API la devuelve
como `prompt_version`. Una prueba fija la huella SHA-256 del system prompt, el
codebook que lleva adentro, la plantilla del prompt del usuario y el esquema de
la respuesta: si alguno cambia sin subir la versión, la prueba falla.

## Roadmap

- **Triangulación**: validar el agrupamiento contra una muestra anotada a
  mano (precisión y cobertura de los grupos) y evaluar si embeddings o
  entidades compartidas mejoran el TF-IDF. GDELT como ampliador de fuentes.
- **Síntesis**: rehacerla cuando un grupo gane fuentes (hoy se borra y se
  regenera en la corrida siguiente) y medir su fidelidad a las fuentes.
- **Manual**: endpoint autenticado para enviar texto/URL → clasificar →
  guardar (el flujo manual del prototipo).
