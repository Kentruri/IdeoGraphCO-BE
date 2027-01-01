# Despliegue público del prototipo (Vercel, plan Hobby gratuito)

## Qué quedó dónde

| Pieza | URL | Proyecto de Vercel | Qué lleva |
|---|---|---|---|
| Front | https://ideographco.vercel.app | `ideographco` | `IdeoGraphCO-FE` en `main` (8524f30), sin cambios |
| API | https://ideographco-api.vercel.app/api/v1 | `ideographco-api` | `src/` y `data/demo.db`: 116 historias y 127 artículos, **sin textos completos** |
| Modelo | https://ideographco-modelo.vercel.app | `ideographco-modelo` | `inference/` sin PyTorch y el ONNX de `beto-cribado-s42` |

- Los pesos del modelo y la base viajan dentro de cada función y no se pueden descargar: `vercel.json`
  deja como archivos estáticos solo `public/` (un `robots.txt` que pide no indexar). Sin esa línea,
  Vercel serviría todo el paquete como estático.
- Cuenta de Vercel `kevin-2856`, equipo `kentruris-projects-217dbec4`. Ningún proyecto está conectado a
  GitHub: todo se despliega con la CLI (`npx vercel@latest`) desde este Mac.
- El front lee la lista, el detalle y la mesa de redacción desde la API. La API sirve las clasificaciones
  y explicaciones guardadas en la base, y para la mesa llama al modelo.
- El modelo es el mismo checkpoint del prototipo, exportado a ONNX (`inference/export_onnx.py`). Da la
  misma clase en los 127 artículos y la misma respuesta a 4 decimales que PyTorch (diferencia máxima
  3,2e-6). La API pública nunca lee `articles.text`. La base reducida lo deja vacío y
  `scripts/base_demo.py` verifica que las 143 respuestas públicas de la API son idénticas a las de la
  base completa.

Variables de cada proyecto (ninguna es secreta):

- `ideographco`: `NEXT_PUBLIC_API_URL` y `NEXT_PUBLIC_CLASSIFIER_API_URL` = `https://ideographco-api.vercel.app/api/v1`.
  Se incrustan al compilar: si cambian, hay que volver a desplegar el front. El proyecto tiene fijado el
  framework Next.js; sin eso, Vercel lo sirve como sitio estático y responde 404.
- `ideographco-api`: `CLASSIFIER_MODE=http`, `CLASSIFIER_API_URL=https://ideographco-modelo.vercel.app`,
  `CLASSIFIER_TIMEOUT_SECONDS=120`, `CORS_ORIGINS=https://ideographco.vercel.app`,
  `DESK_EXPLANATION_MODE=off`, `EXPLANATION_MODE=off`.
- `ideographco-modelo`: `VERCEL_SUPPORT_LARGE_FUNCTIONS=1`. La función pesa 594 MB y el límite normal
  es 500 MB; con esta variable Vercel usa «Large Functions» (beta, hasta 5 GB).

## Cómo volver a desplegar

Hoy todo está armado en el worktree `pg/IdeoGraphCO-BE-despliegue` (rama `feat/despliegue-vercel`). Ahí
están el ONNX (`models/beto-cribado-s42-onnx`, fuera de git) y las carpetas `build/vercel/api` y
`build/vercel/modelo`, ya enlazadas con sus proyectos (`.vercel/`, que `preparar_vercel.py` conserva).
La base completa y el entorno de Python son los de `pg/IdeoGraphCO-BE`.

```bash
cd ~/Desktop/university/pg/IdeoGraphCO-BE-despliegue
../IdeoGraphCO-BE/.venv/bin/python scripts/preparar_vercel.py --base ../IdeoGraphCO-BE/data/ideographco.db --modelo models/beto-cribado-s42-onnx
npx vercel@latest deploy --prod --cwd build/vercel/api
npx vercel@latest deploy --prod --cwd build/vercel/modelo
```

`--solo api` o `--solo modelo` arma una sola carpeta (la del modelo tarda más en subir: 447 MB). En otra
copia del repositorio, primero exporta el ONNX (paso 1 de la sección siguiente) y enlaza cada carpeta
una vez: `npx vercel@latest link --yes --project ideographco-api --cwd build/vercel/api`, y lo mismo
con `ideographco-modelo`.

Front: `pg/IdeoGraphCO-FE-despliegue` es un worktree desacoplado de `IdeoGraphCO-FE` en `origin/main`, ya
enlazado con `ideographco`. Ponlo en la versión que quieras publicar y corre:

```bash
cd ~/Desktop/university/pg/IdeoGraphCO-FE-despliegue
npx vercel@latest deploy --prod
```

### Cambiar el modelo (por ejemplo, después del benchmark)

1. Exporta el checkpoint nuevo con el Python del entorno de ML (`IdeoGraphCO/.venv`, que ya trae torch),
   con `onnx==1.23.2`, `onnxscript==0.7.2` y `onnxruntime==1.32.0` instalados (las versiones probadas):
   `HF_HUB_OFFLINE=1 python -m inference.export_onnx --artifact ../IdeoGraphCO-BE/models/<nuevo> --out models/<nuevo>-onnx --check-db ../IdeoGraphCO-BE/data/ideographco.db`.
   Se detiene si alguna clase difiere de la de PyTorch.
   XLM-RoBERTa large pesa 2,2 GB y no cabe así. Se exporta con `--bits 8`, que guarda cada peso en un
   byte y hace las cuentas en fp32, y la paridad se mide con las noticias de validación de su corrida:
   `--check-run <corrida>/val_predictions.jsonl <paquete>/dataset_9clases.jsonl` en lugar de `--check-db`.
   Se detiene si cambia la clase en más del 1 %.
2. Reclasifica la base con el modelo nuevo sirviéndose en local (`scripts/reclasificar.py`) y rehaz las
   explicaciones de las que cambiaron (`scripts/explicar.py`). Si no, la lista mostraría las clases del
   modelo viejo y la mesa las del nuevo. Ese comando también agrega a la base la columna de
   `sin_encuadre`, que una base anterior no tiene y sin la cual `preparar_vercel.py` no puede armar la API.
3. Arma las dos carpetas con `--modelo models/<nuevo>-onnx` y despliega la API y el modelo como arriba.

## Límites del plan gratuito

- Cada función tiene 2 GB de memoria y 1 vCPU. El modelo usó unos 0,7 GB en la prueba local. La duración máxima está
  configurada en 120 s (Hobby permite 300 s).
- Clasificar en la mesa tarda unos 3 s para una noticia típica (unos 4.700 caracteres) y hasta 15 s para
  la más larga (23.000 caracteres, 16 ventanas). En el Mac tarda 0,5 s y 2,2 s.
- Hobby incluye 4 h de CPU activa al mes: a unos 3 s por noticia, alcanza para unas 4.800
  clasificaciones. El plan Hobby no cobra excedentes: al pasar sus límites, Vercel avisa y puede pausar
  los proyectos hasta el mes siguiente.
- Las funciones se duermen sin uso. Medido tras 10 a 20 minutos sin peticiones, la primera respuesta de
  la API tardó unos 2 s y la del modelo unos 2,5 s; la primera clasificación en la mesa suma ambas
  esperas a la inferencia. Del front, solo la página de cada noticia (`/noticia/...`) es una función
  (de Node) que se duerme; las demás páginas son estáticas.
- 100 GB de transferencia y 5.000 optimizaciones de imagen al mes. Las fotos vienen de los medios.
  Cuando el optimizador de Vercel no logra traer una (hoy pasa con Las2orillas, que le responde 502), el
  front la pide directamente al medio.
- Uso no comercial.

## Lo que no está en el despliegue

- Los textos completos de las noticias: se ven titular, bajada, extracto de hasta 320 caracteres, foto y
  enlace al medio.
- La explicación en vivo de la mesa (`DESK_EXPLANATION_MODE=off`: `/api/v1/explain` responde 503). Usa el
  CLI local `claude -p` y no puede correr en Vercel. Las explicaciones ya generadas de cada noticia sí se
  sirven desde la base.
- El filtro de politicidad de la mesa (Gemini): sin `GEMINI_API_KEY`, la mesa clasifica cualquier texto.

## Apagarlo

Pausar un proyecto sin borrarlo: `npx vercel@latest api /v1/projects/<proyecto>/pause -X POST`
(`/unpause` lo reanuda). Borrarlo con sus despliegues: `npx vercel@latest project rm <proyecto>`.
