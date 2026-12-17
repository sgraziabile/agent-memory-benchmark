# web — Panel local de resultados y experimentos

Interfaz Next.js (App Router, TypeScript, Tailwind CSS 4, Recharts) para el arnés
`agent-memory-benchmark`. Lee `outputs/runs/<timestamp>/` en modo solo lectura y puede
lanzar corridas de la matriz invocando `python -u run.py` como subproceso.

## Correr

```powershell
cd web
npm install
npm run dev      # http://127.0.0.1:3000  (solo localhost)
# producción:
npm run build; npm run start
```

Requisitos: Node 20+, Python en el PATH con las dependencias del arnés instaladas y `.env`
en la raíz del repo. Variables opcionales: `BENCHMARK_ROOT` (raíz alternativa del repo, p. ej.
una copia de `outputs/runs` para presentar en otra máquina) y `PYTHON_BIN` (default `python`).

## Páginas

- `/` (y `/runs`, que redirige a `/`) — índice de corridas (`outputs/runs/*/summary.csv`) **agrupado
  por escenario**: una entrada por `(escenario × directorio de corrida)` con las métricas de ese
  escenario dentro de esa corrida; los grupos muestran nombre/tema/categoría y cuántas corridas
  tiene el escenario, con botón "Seleccionar cargadas". **Paginado con scroll infinito**
  (`GET /api/runs?page=&pageSize=&sort=&levels=&scenario=`, página de 20 al entrar y las siguientes
  se piden solas al acercarse al final). Búsqueda por escenario (substring, debounce 250 ms),
  filtro por nivel (chips multi-select, `L0…L2b`) y orden **dentro de cada grupo** por fecha,
  pass rate, nivel (L0→L2b), tuplas, tokens, costo o turnos con error. Cada fila tiene
  **"Ver escenario"** (`/runs/<dir>?scenario=<id>`, abre la vista de la corrida con el filtro de
  escenario ya aplicado) y "Corrida" (vista completa). Selección múltiple → `/compare?dirs=...`
  (merge newest-wins por identidad, informando duplicados reemplazados).
  El layout en disco no cambia: `run.py` y los scripts siguen escribiendo `outputs/runs/<ts>/`.
- `/runs/[dir]` — KPIs + gráficos (heatmap escenario × serie, pass rate, latencia media,
  pass rate vs tokens con burbuja = latencia, perfil de tokens, recall de pines con IC95 Wilson)
  + tabla de tuplas filtrable por tema/categoría/modelo/nivel/prompt/escenario.
  **"Comparar por"**: toggles `Modelo | Nivel | Modelo + Nivel` (y selector "Otra…" para
  `top_k`, `chunk_size`, `prompt`). El default es inteligente según los datos: varios niveles con
  un solo modelo → compara por **Nivel** (p. ej. L2 vs L2b); varios modelos con un solo nivel →
  por **Modelo**; ambos múltiples → **Modelo + Nivel** (nada se promedia ni colapsa). El caption
  de cada gráfico indica la serie activa y cuántas series hay.
- `/runs/[dir]/[runId]` — inspector de turnos desde `results.json`: destaca **FALLA** (rojo),
  **ERROR** (ámbar), **OK** (verde) y **sin aserciones** (gris); filtro "solo turnos fallidos";
  detalles de aserciones, memorias recuperadas por turno, badges de sesión (`system_event`).
- `/experiment` — formulario con preview del comando y de la cantidad de jobs; cola secuencial
  con log en vivo, estado/progreso, cancelación y link al run exportado. Defaults: modelo de
  embeddings `qwen3-embedding-0.6b` y `--embed-cache` **activado** en `outputs/embed_cache`.
- `/compare?dirs=a,b,c` — misma vista de resultados combinando varias corridas.

## API

`GET /api/runs` (paginado y agrupado por escenario: `page`, `pageSize`, `sort`, `levels`, `scenario`;
devuelve `items: ScenarioRunEntry[]` + `scenarioTotals`) · `GET /api/runs/[dir]` ·
`GET /api/runs/[dir]/turns/[runId]` · `GET /api/catalog` · `GET/POST /api/jobs` ·
`GET /api/jobs/[id]?tail=N` · `POST /api/jobs/[id]/cancel`

## Modelo de ejecución (Opción A)

- `run.py` acepta **1 modelo + 1 prompt + N escenarios + N niveles** por invocación. El formulario
  hace fan-out: un job por cada combinación `modelo × top_k × chunk_size × chunk_overlap ×
  max_tool_calls` (tope 96 jobs por sweep); cada job exporta su propio `outputs/runs/<ts>/`.
- Cola **secuencial** (un job activo; la cuota de API es el recurso escaso). Estado y logs en
  `.web-jobs/<job_id>.{json,log}` (ignorado por git); al iniciar el server, los jobs
  `running`/`queued` se marcan `interrupted`.
- `spawn` sin shell; los args se arman server-side desde un spec validado contra el catálogo
  (modelos/embeddings/prompts de `configs/*.yaml`, escenarios de `datasets/conversations/**`).
- Sin autenticación: pensado para `127.0.0.1` (no exponer en red).

## Notas

- Tailwind quedó fijado en **4.1.18**: la 4.3.x depende de `magic-string` ESM-only y rompe el
  loader de Next 15 (`ERR_REQUIRE_ESM`).
- `outputs/runs/*` está en `.gitignore`: para presentar en otra máquina copiar `outputs/runs/` y
  usar `BENCHMARK_ROOT`.
- La identidad para el merge newest-wins incluye las variables barridas (`memory_backend`,
  `embedding_model_id`, `top_k`, `chunk_size`, `chunk_overlap`, `max_tool_calls`,
  `documents_ingested`), así un barrido de `top_k` no se colapsa a un único punto.
- El `results.json` se carga lazy solo en el inspector de turnos; el resto de la UI usa
  `summary.csv` (parseado por nombre de columna: los runs viejos sin columnas nuevas quedan en `null`).
