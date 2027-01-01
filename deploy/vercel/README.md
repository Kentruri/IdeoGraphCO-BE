# Despliegue público del prototipo (Vercel, plan Hobby gratuito)

## Qué quedó dónde

| Pieza | URL | Proyecto de Vercel | Qué lleva |
|---|---|---|---|
| Front | https://ideographco.vercel.app | `ideographco` | `IdeoGraphCO-FE` en `main` (18d0be7), sin cambios |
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
   modelo viejo y la mesa las del nuevo. El primer comando también reclasifica las versiones trianguladas y
   agrega a la base la columna de `sin_encuadre`, que una base anterior no tiene y sin la cual
   `preparar_vercel.py` no puede armar la API. El segundo se salta las noticias sin encuadre.
   Si el modelo se exportó con 8 bits, clasifica con ese mismo ONNX (`IDEOGRAPH_RUNTIME=onnx`) y no con el
   artefacto de PyTorch: en una prueba con las 127 noticias, tres mostraban otra clase.
3. Arma las dos carpetas con `--modelo models/<nuevo>-onnx` y publica como dice la sección siguiente.

### Publicar las tres piezas sin mezclar versiones

Con `--skip-domain` cada pieza se sube sin recibir visitas, y `promote` la activa en segundos. El orden es front, API y
modelo: el front nuevo funciona con la API y el modelo anteriores (solo falla el filtro «Sin encuadre»), mientras que el
front anterior mostraría una clase en las noticias que quedaron sin encuadre. Cada `deploy` imprime su dirección, que
hasta el `promote` solo abre con una sesión de Vercel.

```bash
npx vercel@latest deploy --prod --skip-domain --cwd ../IdeoGraphCO-FE-despliegue
npx vercel@latest deploy --prod --skip-domain --cwd build/vercel/api
npx vercel@latest deploy --prod --skip-domain --cwd build/vercel/modelo
npx vercel@latest promote <dirección del front>
npx vercel@latest promote <dirección de la API>
npx vercel@latest promote <dirección del modelo>
```

Para volver atrás, `npx vercel@latest rollback <id anterior>` en cada proyecto y en el orden inverso: modelo, API y
front. El plan Hobby solo regresa al despliegue de producción inmediatamente anterior, así que conviene no publicar
dos veces seguidas el mismo proyecto. Después de un regreso, Vercel deja de activar solo los despliegues nuevos: el
siguiente necesita `promote`.

Este procedimiento sale de la documentación de Vercel y todavía no se ha usado en esta cuenta.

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
- Con el clasificador final los tiempos suben: ver «Medidas del clasificador final».
- 100 GB de transferencia y 5.000 optimizaciones de imagen al mes. Las fotos vienen de los medios.
  Cuando el optimizador de Vercel no logra traer una (hoy pasa con Las2orillas, que le responde 502), el
  front la pide directamente al medio.
- Uso no comercial.

## Medidas del clasificador final

`final-xlm-roberta-large-s42` (XLM-RoBERTa large, nueve salidas) exportado con `--bits 8`. El 1 de enero de 2027 se
midió en Vercel, en dos vistas previas del proyecto `ideographco-modelo` (sin `--prod`). La página pública sigue con
BETO. «Nivel 4» son los mismos pesos con las cuentas en int8 (`accuracy_level` 4 en lugar de 1).

| En Vercel | `beto-cribado-s42` (publicado) | `final-xlm-roberta-large-s42` | Nivel 4 |
|---|---|---|---|
| Función, según `vercel inspect` | 488 MB | 635 MB | 635 MB |
| Memoria máxima, de 2.048 MB | sin medir | 886 MB | 1.108 MB |
| Noticia típica (4.700 caracteres, 3 ventanas) | 3 s | 12,9 s | 9,5 s |
| La más larga de la base (23.000 caracteres, 15 ventanas) | 15 s | 66 y 63 s | 51 s |
| Clasificaciones al mes con 4 h de CPU | 4.800 | 1.100 | 1.500 |

- Son tiempos de CPU de la función, que aquí casi igualan la duración. La típica es la mediana de cinco: de 11,8 a
  13,2 s, y de 9,4 a 9,8 s en el nivel 4. En el navegador se suman unos 0,2 s.
- Ningún texto pasa de 16 ventanas, así que el más largo tardaría unos 70 s (calculado), dentro de los 120 s que
  esperan la función y la API.
- En frío, tras 20 minutos sin uso, la primera clasificación tardó 15,2 s en el navegador: 2 s de arranque y el resto
  de inferencia. En la mesa se suma la espera de la API.
- Dos peticiones a la vez no se reparten el procesador: Vercel abrió una instancia para cada una y tardaron 15,1 y
  15,5 s, arranque incluido.
- **Mismas respuestas que en el Mac.** En 15 noticias, tres de ellas «sin encuadre» y cuatro muy dudosas, la vista
  previa dio la misma clase que el archivo en local, con 0,0001 de diferencia máxima en una probabilidad.
- **El nivel 4 no compensa.** Ahorra una cuarta parte del tiempo, pero no da lo mismo en todos los equipos: en esas 15
  noticias, Vercel y el Mac difieren hasta en 0,06. Frente a la corrida cambia de clase al menos 35 de las 3.491
  noticias de validación, una más de las que admite el mínimo de 99 %. Se midió en el Mac con las 400 más dudosas,
  donde el archivo actual cambia 27. Si las demás no cambian, el F1 macro queda igual: 0,762.
- Paridad del archivo con las 3.491 noticias de validación de su corrida: la misma clase en 3.464 (99,23 %, con un
  mínimo de 99 %) y F1 macro de 0,762, frente a 0,761 antes de convertirlo. Las 960 más dudosas se compararon con el
  archivo ONNX. Las otras 2.531, con la misma cuantización en PyTorch, que da la clase del ONNX en las 573 noticias que
  pasaron por los dos.
- En el Mac (M4 Pro en bajo consumo, un hilo) tarda 14,8 y 76,5 s, y 7,9 y 38,0 s en el nivel 4, sin la unidad de
  matrices del procesador (`mlas.disable_kleidiai`), que Vercel no tiene. Con ella, 2,9 y 15,3 s.
- El mayor de sus archivos pesa 96 MB y la función sigue necesitando `VERCEL_SUPPORT_LARGE_FUNCTIONS=1`. Esa variable
  solo existe para producción. Para una vista previa hay que pasarla en la orden:
  `npx vercel@latest deploy --env VERCEL_SUPPORT_LARGE_FUNCTIONS=1 --build-env VERCEL_SUPPORT_LARGE_FUNCTIONS=1 --cwd build/vercel/modelo`.
- Las vistas previas piden iniciar sesión en Vercel con una cuenta que tenga acceso al proyecto, y ni los pesos ni el
  código se pueden descargar de ellas. Vercel las borra a los 30 días, menos los tres despliegues más recientes.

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
