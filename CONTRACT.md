# Contrato BE ↔ FE — v2 (2026-07-29; `/classify` con filtro de dominio y filtros del listado, 2026-11-04; explicación de la clasificación, 2026-11-10; explicación en vivo y fichas de revisión, 2026-11-18; novena salida `sin_encuadre`, 2027-01-01)

Contrato de datos entre **IdeoGraphCO-BE** (este repo) e **IdeoGraphCO-FE**.
Todos los campos van en `snake_case`.

**Fechas** (`published_at`, `generated_at`): ISO 8601 **siempre en UTC con
zona**, sufijo `Z` (`"2026-07-30T12:21:00Z"`), con SQLite y con Postgres. La
ingesta guarda en UTC (las fechas del RSS vienen en UTC; una fecha de los
metadatos con otro desfase se pasa a UTC; una sin zona se toma como UTC).
El FE decide la zona en que la muestra.

**Medios**: `source_name` es el slug del catálogo (`lasillavacia`), estable
para filtrar o enlazar; `source_display_name` es el nombre para mostrar
(`La Silla Vacía`). Si un slug ya no está en el catálogo, ambos traen el slug.

## Conceptos

- **Article**: un artículo real publicado por un medio colombiano. Cada uno
  tiene su **propia clasificación ideológica** (se ejecuta al guardarse).
- **Story**: la unidad que se lista y se navega. Agrupa 1..5 articles de
  medios distintos que cubren el mismo hecho (Fase 2, automática tras cada
  ingesta: búsqueda dirigida de coberturas en el catálogo y similitud TF-IDF
  de titular + entradilla, ventana de 48 h, un artículo por
  medio, y solo si al menos 3 medios cubren el hecho). Puede tener una
  **versión triangulada** (`synthesized`, nullable):
  un texto sintético que un LLM redacta solo con hechos de esas fuentes, cuando
  al menos 3 medios del mismo hecho lo confirman (Fase 3).
- La noticia **clasificada** de una story es siempre la original de su
  representativo (el primer medio en reportar). La síntesis no la reemplaza:
  se clasifica aparte con el mismo modelo (`synthesized.classification`) para
  comparar encuadres.
- El público **no ve el texto completo** de los articles originales: ve
  título + snippet + clasificación + link al medio. El único cuerpo completo
  que se publica es el de la sintética (contenido generado propio, etiquetado).
- La clasificación del detalle trae una **explicación** (`explanation`,
  nullable): un párrafo de 3 o 4 frases sobre qué elementos del texto
  corresponden a la clase predicha y, si la segunda clase llega al 20 %,
  también a esa. La redacta un LLM a partir del texto, la distribución y el
  codebook (`src/explanation`); **no es el razonamiento del clasificador**.
  Se genera una vez por clasificación y se guarda; si el artículo se
  reclasifica, la API manda `null` hasta que se vuelva a generar
  (`scripts/explicar.py`).

## Las 8 clases (compartidas con IdeoGraphCO y el FE)

`personalismo, institucionalismo, populismo, doctrinarismo, soberanismo,
globalismo, conservadurismo, progresismo`

```jsonc
// ClassificationDTO — presente en cada article clasificado
{
  "label": "populismo",                  // la más probable de las 8
  "probabilities": { "personalismo": 0.12, /* …8 claves, suman 1.0 */ },
  "model_version": "mock-0.2.0",         // o la versión real del clasificador
  "sin_encuadre": {                      // null si clasificó un modelo de ocho salidas
    "probability": 0.18,                 // frente a las ocho clases, en [0, 1]
    "predicted": false                   // true si es la más probable de las nueve
  }
}
```

**`sin_encuadre`** es la novena salida del clasificador final: el texto es
político, pero no encuadra ideológicamente el hecho. No es una clase
ideológica, así que va aparte y lo demás no cambia: `label` siempre es una de
las ocho, y `probabilities` trae las ocho y suma 1. Un cliente que ignore el
campo funciona igual que antes.

- Con `predicted: true` el modelo no le asigna ninguna ideología al texto:
  `label` es solo la más probable de las ocho.
- `probabilities` dice cómo se reparten las ocho entre sí. La probabilidad de
  una clase entre las nueve es
  `(1 - sin_encuadre.probability) * probabilities[clase]`; esas ocho más
  `sin_encuadre.probability` suman 1.
- El filtro `ideology` del listado usa lo que el modelo predijo: con
  `predicted: true`, la noticia sale con `ideology=sin_encuadre` y no con la
  clase de su `label`.
- Con `predicted: true` no hay clase que explicar: el detalle trae
  `explanation: null` y `/explain` termina con `no_frame`. En las demás, la
  segunda clase se explica si llega al 20 % entre las nueve.

## Endpoints

### `GET /api/v1/stories?page=1&page_size=9&source_category=nacional&ideology=populismo&published_from=2026-07-01&q=reforma`

Listado paginado. Solo stories con `status = "published"`. Orden:
`published_at DESC, id DESC`. Todos los filtros son opcionales y se combinan
con Y; `total_items` y `total_pages` cuentan lo que queda después de filtrar.

| Parámetro | Valor | Filtra |
|---|---|---|
| `page` | ≥ 1 (por defecto 1; si pasa de `total_pages`, se responde la última) | — |
| `page_size` | 1 a 50 (por defecto 9) | — |
| `source_category` | una de las 7 categorías | categoría del artículo representativo |
| `ideology` | una o varias de las 8 clases o `sin_encuadre`, repitiendo el parámetro (`?ideology=populismo&ideology=progresismo`) o separadas por comas (`?ideology=populismo,sin_encuadre`) | lo que el modelo predijo para el representativo: su clase (`classification.label`) o `sin_encuadre`; basta con que coincida una |
| `published_from` | fecha `YYYY-MM-DD` o fecha y hora ISO 8601 | `published_at` ≥ ese límite |
| `published_to` | fecha `YYYY-MM-DD` o fecha y hora ISO 8601 | `published_at` ≤ ese límite |
| `q` | texto, máx. 200 caracteres | título, subtítulo o medio de cualquier artículo de la story (sin tildes ni mayúsculas) |

- Un parámetro vacío (`?source_category=`, `?ideology=`, `?published_from=`)
  se ignora. Una categoría, una clase o una fecha que no se reconoce
  responde `400` con `{ "detail": "…" }`.
- **Fechas.** Con solo la fecha (`2026-07-01`), el límite es ese día
  calendario **en UTC**, completo e inclusivo: `published_from` toma sus
  00:00 y `published_to` llega hasta sus 23:59:59.999999. Con fecha y hora
  (`2026-07-01T05:00:00Z`, `2026-07-01T00:00:00-05:00`) se usa ese instante
  exacto, también inclusivo; sin zona se asume UTC. En la URL, el `+` de una
  zona se escribe `%2B`. Para filtrar por días de otra zona (p. ej. la del
  navegador), el cliente envía los instantes de su medianoche: el FE manda
  `published_from=<00:00 local en UTC>` y `published_to=<23:59:59.999 local en UTC>`.
  Un rango invertido no es error: devuelve 0 resultados.

```jsonc
{
  "items": [
    {
      "id": "st_9f2c…",
      "slug": "reforma-pensional-conciliacion-3fa9b2",
      "title": "…",                       // título del artículo representativo
      "subtitle": "…" ,                   // nullable
      "source_name": "eltiempo",          // slug del catálogo
      "source_display_name": "El Tiempo", // nombre para mostrar
      "source_category": "nacional",      // nacional|independiente|regional|institucional|judicial|opinion|gremial
      "author": "…",                      // nullable
      "published_at": "2026-07-29T13:30:00Z",  // UTC
      "image_url": "https://…",           // nullable
      "reading_time_minutes": 4,
      "classification": { /* ClassificationDTO */ },  // del representativo
      "sources_count": 1,                 // # de fuentes en la story
      "has_synthesized": false
    }
  ],
  "page": 1, "page_size": 9, "total_items": 42, "total_pages": 5
}
```

**Artículo representativo**: el article con `published_at` más antiguo de la
story (el primero en reportar). Determina título/medio/clasificación del listado.

### `GET /api/v1/stories/{slug}`

Detalle completo. Los errores usan el formato estándar de FastAPI:
`404`/`400` responden `{ "detail": "…" }`.

```jsonc
{
  // …mismos campos del item de listado, más:
  "keywords": ["reforma pensional", "congreso"],
  "explanation": {                        // null si aún no se generó (o quedó vieja)
    "text": "La nota presenta … (3 o 4 frases)",
    "classes": ["globalismo", "personalismo"],  // la predicha y, si llega al 20 %, la segunda
    "model": "claude-opus-5-5",           // LLM que la redactó
    "prompt_version": "1",                // versión de los prompts; null en las escritas antes de guardarla
    "generated_at": "2026-11-10T21:00:00Z",
    "disclaimer": "Explicación redactada por IA a partir de la clase que asignó el modelo y del codebook."
  },
  "synthesized": {                        // null si no hay síntesis
    "title": "…",
    "body": ["párrafo 1", "párrafo 2"],
    "model": "gemini-2.5-flash",
    "generated_at": "2026-07-29T18:00:00Z",
    "disclaimer": "Texto sintético generado por IA a partir de 4 medios que cubrieron el mismo hecho, …",
    "classification": {                   // nullable: el mismo clasificador sobre la síntesis
      "label": "conservadurismo", "probabilities": { /* 8 clases */ },
      "model_version": "beto-cribado-s42"
    }
  },
  "sources": [                            // SIEMPRE ≥1; cada una con su clasificación
    {
      "id": "a1b2c3d4e5f6a7b8",
      "source_name": "eltiempo",
      "source_display_name": "El Tiempo",
      "source_category": "nacional",
      "title": "…",
      "snippet": "Primeras ~300 caracteres del artículo…",  // NUNCA el body completo
      "url": "https://www.eltiempo.com/…",   // link al artículo original
      "author": "…",                      // nullable
      "published_at": "2026-07-29T15:05:00Z",
      "classification": { /* ClassificationDTO */ }          // nullable si pending
    }
  ]
}
```

### `GET /api/v1/health`

`{ "status": "ok", "version": "0.1.0", "desk_explanations": false }`

`desk_explanations` dice si la mesa puede ofrecer la explicación en vivo
(`DESK_EXPLANATION_MODE=claude_cli`). El FE solo muestra el botón si es `true`.

### `POST /api/v1/classify`

Mesa de redacción: clasifica un texto pegado por el usuario **sin
guardarlo**. Usa el mismo clasificador que la ingesta (`CLASSIFIER_MODE`).

**Filtro de dominio opcional.** El modelo se entrenó solo con noticias
políticas colombianas. Si el BE tiene `GEMINI_API_KEY`, antes de clasificar
el texto pasa por el **mismo filtro de politicidad de la ingesta**
(`src/ingestion/political_filter.py`: Gemini 2.5 Flash-Lite, que escala a
Flash si su confianza es < 0,7; solo el cuerpo, recortado a 3.000
caracteres). Tres casos:

| Caso | Qué hace | `political_filter` |
|---|---|---|
| Sin `GEMINI_API_KEY` (lo normal hoy) | No llama a ningún LLM: se confía en el usuario y se clasifica todo texto de 40 a 30.000 caracteres. Un aviso al arrancar en el log. | `"disabled"` |
| Con clave, el filtro acepta el texto | Clasifica. | `"passed"` |
| Con clave, el filtro no lo acepta | **No** clasifica: 422 `not_political`. | — |
| Con clave, el filtro falla (cuota, caído, respuesta ilegible) | Clasifica igual, sin bloquear (un solo intento, sin esperas); aviso en el log. | `"unavailable"` |

```jsonc
// request
{ "title": "…",   // opcional (máx. 300); el modelo se entrenó con titular + cuerpo
  "text": "…" }   // 40 a 30.000 caracteres

// 200 → ClassificationDTO + political_filter
{ "label": "institucionalismo", "probabilities": { /* 8 clases */ },
  "model_version": "beto-cribado-s42",
  "sin_encuadre": null,                // o { "probability": 0.18, "predicted": false }
  "political_filter": "disabled" }   // "disabled" | "passed" | "unavailable" (ver tabla)

// 422 not_political → solo con clave: el filtro dice que no es una noticia política colombiana
{ "detail": "El texto no parece una noticia política colombiana; …",
  "code": "not_political",
  "category": "nonpolitical_article",  // nonpolitical_article | biography_static | garbage
  "confidence": 0.97,                  // nullable
  "reason": "Receta de cocina" }       // ≤ 12 palabras, la escribe el filtro

// 422 de validación (texto fuera de rango) → formato estándar de FastAPI,
//     { "detail": [ … ] } sin `code`
// 503 → clasificador no disponible ({ "detail": "…" })
```

El FE distingue los dos 422 por `code === "not_political"`.

### `POST /api/v1/explain` (Server-Sent Events)

Explicación en vivo de la mesa de redacción. Recibe lo mismo que `/classify`,
clasifica el texto por su cuenta (nunca explica una clasificación que mande el
cliente) y transmite la explicación mientras `claude -p` la escribe. No guarda
nada. Atiende una explicación a la vez (por proceso del BE, que corre con un solo
worker).

Antes de abrir el stream:

- 422 de validación, con el formato estándar de FastAPI (como `/classify`).
- 503 `{ "detail": "La explicación en vivo no está activa en este servidor (DESK_EXPLANATION_MODE=off).", "code": "explanations_disabled" }`.

Si no, `200 text/event-stream`. Cada evento es una línea `event:` y una línea
`data:` con JSON:

| Evento | `data` | Cuándo |
|---|---|---|
| `classification` | ClassificationDTO + `political_filter`, igual que la respuesta 200 de `/classify` | Primero, si el texto se pudo clasificar |
| `status` | `{ "phase": "thinking" }` o `{ "phase": "writing" }` | El LLM empezó a razonar o a escribir. Se repite en cada intento |
| `delta` | `{ "text": "La nota " }` | Caracteres nuevos del párrafo, en orden |
| `retry` | `{ "reason": "copió una frase de la nota (12 palabras seguidas o más)" }` | El borrador mostrado se descarta y viene otro intento: una regla rota (una vez como máximo) o una respuesta que `claude -p` rechazó por el esquema |
| `explanation` | ver abajo | Al final: la salida estructurada, validada en el servidor |
| `error` | `{ "code": "busy", "detail": "texto para mostrar", "category": null, "reason": null }` | Termina el stream sin explicación |

```jsonc
// evento explanation
{ "text": "La nota presenta el resultado electoral (3 o 4 frases)",
  "classes": ["globalismo", "personalismo"],   // la predicha y, si llega al 20 % de lo que muestra la web, la segunda
  "support": { "globalismo": "medio", "personalismo": "bajo" },  // lectura del LLM, no acierto del clasificador
  "model": "claude-opus-5-5",
  "prompt_version": "2",
  "disclaimer": "Explicación redactada por IA a partir de la clase que asignó el modelo y del codebook." }
```

Códigos de `error`:

- `busy`: ya hay una explicación en curso.
- `not_political`: el filtro de politicidad rechazó el texto (solo con `GEMINI_API_KEY`). Trae `category` y `reason`.
- `no_frame`: el modelo dejó el texto sin encuadre (`sin_encuadre.predicted`); llega después de `classification` y no gasta cuota.
- `classifier_unavailable`: el clasificador no respondió.
- `explainer_unavailable`: no hay binario `claude`, no hay sesión o se acabó la cuota.
- `explanation_failed`: las dos redacciones rompieron una regla, o `claude -p` falló o superó el tiempo. `reason` dice cuál.

El `text` del evento final es el párrafo limpio (sin rayas y en un solo
párrafo) y puede diferir un poco de la suma de los `delta`: el FE lo reemplaza
al llegar. Mientras no hay eventos, el stream manda comentarios `: ping` cada
15 s. Si el cliente corta la conexión, el BE mata el proceso de `claude -p`.
`EventSource` solo hace GET, así que el FE lee el stream con `fetch`.

### `POST /api/v1/explanation-reviews`

Ficha de revisión de una explicación en vivo. Responde 503
`explanations_disabled` igual que `/explain`. Es lo único de la mesa que guarda
el texto pegado, y solo cuando alguien guarda la ficha.

```jsonc
// request
{ "title": "Reforma aprobada",       // opcional (máx. 300)
  "text": "texto que se explicó",    // 40 a 30.000 caracteres
  "classification": { "label": "globalismo", "probabilities": { /* 8 clases */ },
                      "model_version": "beto-cribado-s42" },
  "explanation": {                   // el evento explanation tal como llegó
    "text": "párrafo", "classes": ["globalismo", "personalismo"],
    "support": { "globalismo": "medio", "personalismo": "bajo" },
    "model": "claude-opus-5-5", "prompt_version": "1" },
  "review": {                        // lo que decide quien revisa
    "support": { "globalismo": "alto", "personalismo": "bajo" },  // llega prellenado con explanation.support
    "revised_text": "párrafo corregido",   // opcional (máx. 2.000); vacío cuenta como null
    "fits_text": "en_parte",               // si | en_parte | no
    "neutral": true,
    "notes": "comentario" } }              // opcional (máx. 500)

// 201
{ "id": "3f2a9c0e5b7d4e1fa6c8b2d9e0f1a3b4", "created_at": "2026-11-18T15:00:00Z" }
```

422 (formato estándar de FastAPI) si `probabilities` no trae las 8 clases, una
sale del rango de 0 a 1 o no suman 1 (tolerancia 0,01); si
`sin_encuadre.probability` sale de ese rango; si la primera clase explicada no
es la predicha; si hay una clase desconocida o repetida; si
`explanation.support` o `review.support` no califican exactamente cada clase
explicada; si un nivel no es alto, medio o bajo, o si un largo se pasa.

## Reglas de renderizado para el FE

1. El cuerpo principal del detalle es siempre la noticia original: el
   snippet del representativo + botón "Leer en {source_display_name}" hacia
   `url`. Después va el mapa de calor de esa noticia y, si `synthesized`
   existe, la **versión triangulada** en su propia sección (nunca en lugar de
   la original), seguida del libro de fuentes. En la UI el medio siempre se
   nombra con `source_display_name`.
2. `synthesized` siempre se muestra con su `disclaimer` visible y rotulado
   como texto sintético generado por IA.
3. `classification` puede ser `null` en `sources[]` (clasificación pendiente);
   en el item de listado nunca es `null` (una story no se publica sin
   clasificar su representativo).
4. Campos nullable: `subtitle`, `author`, `image_url`, `explanation`,
   `synthesized`, `sources[].classification` y `sin_encuadre` dentro de
   cualquier clasificación.
5. `explanation` va bajo la clase predicha, siempre con su `disclaimer`
   visible. Si es `null` no se muestra nada en su lugar. Explica la
   clasificación del detalle (la del representativo), no la de las demás
   fuentes. Solo la trae el detalle, no el listado.
6. La explicación en vivo de la mesa sigue la regla 5: el `disclaimer` va
   siempre visible y el borrador que llega en `delta` se reemplaza por
   `explanation.text` al final. `support` solo aparece en la ficha de
   revisión, rotulado como la lectura de la IA.

## Diferencias vs. el mock actual del FE (migración)

| Mock FE hoy | Contrato v2 |
|---|---|
| `GET /api/articles` | `GET /api/v1/stories` |
| `GET /api/articles/{slug}` | `GET /api/v1/stories/{slug}` |
| detalle con `body: string[]` del artículo | detalle con `synthesized` nullable + `sources[]` con snippet |
| `classification` obligatoria en detalle | obligatoria en listado; nullable por fuente |
| — | nuevos: `sources_count`, `has_synthesized`, `sources[]`, `synthesized` |
