# L2c — Memoria sobre archivos con recuperación por interacción directa con el corpus (DCI)

> **Status:** 📋 PLAN / contrato congelado (2026-12-15) — **sin código todavía**.
> **Plazo:** defensa en marzo 2027 → L2c time-boxed; gates en §10.
> **Origen:** lectura de Li et al. 2026 (`arXiv:2605.05242`, *Beyond Semantic Similarity:
> Rethinking Retrieval for Agentic Search via Direct Corpus Interaction*) y *Is Grep All You
> Need? How Agent Harnesses Reshape Agentic Search* (`arXiv:2605.15184`), más las
> decisiones tomadas el 2026-12-15.
> **Alcance:** backend de archivos + agente `level_2c_file_dci` + prompt `agentic_files` +
> `scripts/dci_report.py` + tests + SPEC/README. **No** toca corpus, YAMLs,
> `core/metrics.py` (política), CSV ni el backend vector.
> **Fuera de alcance:** L3/L4, corpus D3, celdas nuevas, multi-modelo, RL/fine-tuning.
> **Relacionados:** `SPEC.md §4–5`, `README.md` (Roadmap, Research Log),
> `TODOs/l2b-telemetry-contract-todo.md`, `TODOs/l2b-sequencing-plan.md`,
> `notes/2026-11-05_l2_document_corpus_size_curve.md`, `CORPUS_VALIDITY.md §3.3`.

---

## 0. Qué es L2c y qué no

**Definición.** L2c = `level_2b_agentic_rag` con el **sustrato** cambiado: el store
append-only guarda cada chunk como un "archivo" direccionable por `chunk_id`, y el loop
agéntico (mismo cap `--max-tool-calls`) reemplaza la tool `retrieve_documents(query, k)`
por tres tools de **interacción directa con el corpus (DCI, Li et al. 2026)**:
`list_files`, `search_files`, `read_file`. Sin embeddings, sin índice vectorial y sin BM25
dentro de las tools (si hay índice, la afirmación "retriever-free" se cae).

**No es un peldaño nuevo de la escalera CoALA.** Es una rama de L2/L2b: un eje de
**sustrato/interfaz** (vector vs archivos), no de estrategia. La matriz del capítulo:

| | one-shot (una consulta) | agéntico (tool loop) |
|---|---|---|
| **vector (dense)** | L2a | L2b |
| **archivos (léxico, DCI)** | *L2a-files* (opcional, §6.4) | **L2c** |

**Claim a defender (lo que los papers no tienen).** Medir DCI dentro de un arnés fijo
(mismo LangGraph, mismo modelo, mismo cap, mismas celdas con pines de evidencia) y
descomponer **estrategia × sustrato**. Los dos papers admiten que el *harness* (Chronos vs
Claude Code vs Codex) y el dominio literal son su confound; nuestro arnés fijo es la
fortaleza de validez interna.

**Qué NO es.** No replicamos los scaffolds del paper (Lite = `bash`+`read`, CC = Claude
Code; cap de 300 turnos): nuestro arnés es un **tercer scaffold**, determinístico y de 3
tools tipadas, con cap de 3 llamadas (los corpus son de 1–60 docs con evidencia pined).
Los valores absolutos no son comparables con los del paper; sí las conclusiones direccionales.

**Anclas bibliográficas.** `arXiv:2605.05242` (DCI, fundacional); `arXiv:2605.15184`
(grep vs vector × harness × delivery); `arXiv:2606.06880` (interaction space / RISE);
`arXiv:2310.08560` (MemGPT, memoria como OS); Anthropic *Effective context engineering*
(JIT retrieval, memoria basada en archivos); `arXiv:2309.02427` (CoALA);
follow-ups: GrepSeek `2605.29307`, MARS `2611.09090`, Agentic-Grep `2612.13150`,
RunningTab `2610.10444`.

---

## 1. Identidad, registro y CLI

| Campo | Decisión |
|---|---|
| level id | `level_2c_file_dci` |
| alias CLI | `"2c": "level_2c_file_dci"` en `LEVEL_ALIASES` |
| flags | `requires_memory_backend = True`, `supports_tool_calls = True` |
| backend | `files` (nuevo; `--backend files` en `_resolve_backend_choice`) |
| embeddings | **no** — `_build_memory_backend` para `files` no construye embedder ni pide API key |
| `memory_backend_config` | `backend: files`, `embedding_model_id: null`, `chunk_size`, `chunk_overlap`, `top_k` (registrado, L2c no lo usa), `max_tool_calls`, `max_tool_output_chars`, `max_search_hits`, `prompt_id: agentic_files` |
| prompt | **nuevo** `agentic_files` en `configs/prompts.yaml` = copia byte-a-byte de `agentic_retrieval` con la única guía cambiada para nombrar las 3 tools. **No** editar `agentic_retrieval` (hay corridas históricas) |
| modelo de referencia | `deepseek-v4.1-flash` (non-thinking), el mismo de las corridas L2b. Evitar rutas *thinking* (`max_tokens=2048` se consume en CoT) |
| tests existentes a actualizar | `tests/test_harness_m5.py::test_only_l2b_supports_the_tool_loop` (hoy afirma que **solo** L2b; pasa a `{level_2b_agentic_rag, level_2c_file_dci}`). `test_retrieval_levels_require_backend_in_registry` ya cubre `level_2*` por prefijo |

---

## 2. Backend de archivos (`FileMemoryBackend`)

- Nuevo: `agents/level_2_episodic_rag/backends/files.py`, subclase de `EpisodicMemoryBackend`.
- **Misma ingesta y mismo chunker** que `VectorMemoryBackend` (`{chunk_id}_c{i}`,
  `parent_chunk_id`): **no** almacenar documentos enteros sin chunkear. Motivo: los pines a
  nivel sub-chunk ya existen (`asset_registry_01_c0`, `calibration_register_02_c1`,
  `prevalence_c01_c0`, `prevalence_c06_c1`) y la comparabilidad con L2a/L2b exige el mismo
  universo de chunks. Desviación de DCI puro (documento entero): se declara como limitación.
- Runtime = dict en memoria con vista tipo ruta (`chunk_id` = path); `reset()` limpia;
  `export_snapshot()` materializa `memory/<run_id>/files/<chunk_id>.md` (auditoría).
  Sin FS real en runtime: determinismo y portabilidad (Windows).
- `retrieve(query, top_k, exclude_session_id)` es `@abstractmethod`: implementarlo como
  **top-k literal determinista** (rankear por tokens del query matcheados, desempate fijo,
  misma exclusión de sesión chat) = brazo L2a-files gratis (§6.4). No `NotImplementedError`.
- `corpus_stats()` opcional para el manifest (ya hay fallback guardado en el runner).

---

## 3. Tools: interfaz, evidencia y caps

| Tool | Firma | Devuelve | Evidencia para pines |
|---|---|---|---|
| `list_files` | `(prefix: str = "")` | listado tipo `ls`: `chunk_id`, tamaño, `doc`/`chat`; filtrable por prefijo; sin contenido; tope ~200 líneas/8k chars + `... N more` | **No** (solo nombres: un `ls` no satisface `must_retrieve_chunk` ni dispara `must_not_retrieve_chunk decoy_02`) |
| `search_files` | `(pattern: str, max_hits: int = 5)` | substring **literal case-insensitive** (`grep -F -i`), sin regex ni stemming; header `N lines in M files; showing first K`; hits `chunk_id:line: texto`; `max_hits` clampado por el run (default 5 = `top_k`); patrón vacío = se registra sin tocar el store | **Sí**, solo los chunks cuyas líneas efectivamente se mostraron |
| `read_file` | `(chunk_id: str, start_line: int = 1, end_line: int \| None = None)` | líneas numeradas (`1: ...`); default chunk completo; tope `max_tool_output_chars` con aviso de rango; `chunk_id` inexistente → `no such file: X — use list_files or search_files`, llamada registrada con `chunk_ids: []` | **Sí**, el chunk leído (contenido devuelto) |

Reglas transversales:

- **Todas** las invocaciones consumen `max_tool_calls` (incluida `list_files`); al agotarse,
  mismo `_BUDGET_EXHAUSTED_MESSAGE` de L2b (`agents/level_2b_agentic_rag/graph.py:81`) y el
  modelo responde sin tools; `tool_call_cap_hit` reutilizado.
- **`chunk_id` visible en el output = parte de la interfaz** (necesario para encadenar
  `search_files → read_file`). No viola la regla *content-only*: esa regla es del bloque
  auto-inyectado de L2a/L2b, no del retorno de una tool.
- **Docstrings = interfaz** (hallazgo Exp 1 de "Is Grep All You Need?"): decir que la
  búsqueda es literal, que use identificadores exactos, que `list_files` no devuelve
  contenido, que `read_file` acepta rangos, que si no matchea pruebe sinónimos/prefijos.
- Sin regex en v1; sin write/delete/edit (append-only; L3); sin `subprocess grep`
  (`pathlib` + `re`, UTF-8); deterministas (orden estable).
- Sin `wc/head/tail/stat` como tools: las cubren `read_file(start_line, end_line)` y el listing.
- **Confound del corpus propio:** los `doc_id` son semánticos (`doc_power_audit_room3`,
  `prevalence_c06`, `split_rows_01`) y `list_files` los revela — algo que L2a/L2b nunca
  exponen (bloque content-only). Documentarlo como diferencia de interfaz; arma de control
  con nombres opacos = opcional, no v1.

---

## 4. Contexto y presupuestos

Del paper: L1/L2 = tope por salida de tool (50k/20k chars), L3 = compaction, L4 = summarization.

| Política del paper | Decisión en L2c |
|---|---|
| Cap por salida de tool | **Se implementa**: `max_tool_output_chars = 20_000` + aviso de truncado (`... [truncated at N chars; K matches in M files — narrow the query or use read_file(start_line, end_line)]`) |
| Compaction de historial (L3) | **No se implementa**: el diseño de L2b ya la excede (los `ToolMessage` son efímeros; solo el `AIMessage` final se persiste, `graph.py:380`). Nota: tampoco persiste el `AIMessage` con `tool_calls`, así que no hay placeholder entre turnos (más estricto que L3; se declara) |
| Summarization (L4) | **No**: innecesaria (≤3 llamadas), metería llamadas LLM ocultas en el loop (rompe el presupuesto pareado), y el paper mide L4 (73 %) < L3 (77 %) |

**Presupuestos (no chocan entre sí):**

| Presupuesto | Valor | Limita | ¿20k chars lo afecta? |
|---|---|---|---|
| `max_tokens` (models.yaml) | 2048 constante, rail no-binding | **completion** (AIMessage + JSON del tool call) | **No** (el `ToolMessage` es **input**) |
| context window | 1M `deepseek-v4.1-flash`, 512k `minimax-m3` | prompt total | No: 20k chars ≈ 5k tok (`estimate_tokens` = len//4) |
| guard de truncado (runner) | `finish_reason == "length"` → error turn | completion | No |
| costo input | $0.10/Mtok (`deepseek-v4.1-flash`) | factura | Sí, es el resultado (P3) |

- Presupuesto de referencia: L2a `k=5` ≤6k chars (~1.5k tok); L2b `3×5` ≤18k chars (~4.5k tok);
  medido en L2b (prevalence): `retrieval_context_tokens_gross` 6 465–8 863 tok en 6–8 llamadas
  ≈ 1.1k tok/llamada. L2c full-cap 3×20k = 60k chars (~15k tok) → reportar
  `retrieval_context_tokens_gross` y `total_tokens`.
- **El cap de 20k no liga con `chunk_size=1200`** (read_file ~1.2k chars; search ~0.6–1.5k):
  es un rail de seguridad, no una variable experimental. Knobs efectivos: `max_search_hits=5`
  y `max_tool_calls=3`. Registrar `truncated: bool` por llamada para medir si liga.
  Bajar el cap (~2–6k) solo si se quiere que sea variable; no en v1.

---

## 5. Telemetría y métricas

**Capa 1 — sin cambios de contrato.** El *call entry* de L2c copia la forma de L2b:
`call_index`, `tool`, `args`, `chunk_ids`, `episodes` (`[{chunk_id, content}]` con lo
devuelto), `context_chars`, `context_tokens`, `latency_ms`, `embedding_* = 0`,
`tool_latency_ms`, `truncated`. Por turno: `retrieval_calls`, `retrieval_call_count`,
`retrieval_skipped`, `tool_call_cap_hit`, `retrieval_context_tokens_gross`,
`retrieved_memories` (unión). **`retrieval_recall` y su política D1–D3 quedan intactos**:
se define sobre `retrieved_memories = union_retrieved_episodes(memories, calls)`
(`core/metrics.py:154`, `core/runner.py:1188`), no sobre el backend; `results.json` ya
exporta `episodes[].content` por llamada (verificado 2026-12-15). No hay columnas nuevas de CSV.

**Capa 2 — métricas de trayectoria, offline** (`scripts/dci_report.py`, patrón de
`retrieval_recall.py`: lee `results.json` + YAML, no toca contratos):

| Métrica | Definición operativa |
|---|---|
| `coverage_all` (turno) | turnos con **todos** los pines `must_retrieve_chunk` satisfechos / turnos con pines |
| `coverage_any` (turno) | turnos con ≥1 pin satisfecho / turnos con pines |
| `coverage_mean` (turno) | media de satisfechos/total por turno (≠ pooled = `retrieval_recall`) |
| `calls_to_first_hit` | índice (1-based) de la primera llamada que trae un pin oro; `null` si nunca |
| `localization` (proxy) | turnos con pin satisfecho: ubicar `must_contain` en el `content` del chunk; segmentar en `W`=100–120 chars; fracción de chars surfeados que caen a ±1 segmento de la ocurrencia |

- "Surfaced" = contenido devuelto por `search_files`/`read_file` (**no** `list_files`).
- La ψ exacta del paper (§3.3) es opcional: si no se copia bien, publicar el proxy con la
  definición explícita (ancho de segmento, ±1).
- **Interpretación**: la localization favorece a L2c por construcción (L2b inyecta chunks
  enteros de 1200 chars; L2c devuelve líneas matcheadas). Es el hallazgo (DCI más preciso
  por unidad de contexto), no un score "mejor". Compañera: `retrieval_context_tokens_gross`
  → "tokens de contexto por token de evidencia".

---

## 6. Experimentos mínimos

**6.1 Tabla principal (pareada, un modelo, cap 3).** Celdas con L2a/L2b ya medidos:
`document_prevalence_trap_01`, `document_prevalence_control_01`,
`document_multihop_bridge_01`, `document_split_binding_01`, `document_split_evidence_01`,
`document_dilution_01`, `document_addendum_revision_01`, `document_cross_thread_01`,
`document_needle_01`, `document_conflict_dilution_01`. Completar L2b donde falte
(≤US$0,001 y 20–40 s por corrida) y correr L2c. **Celdas decisivas** (donde L2a/L2b
fallan): `multihop_bridge`, `split_binding`, `prevalence_trap`; el resto es piso/techo.

**6.2 Análisis por `query_kind`** (lookup 77 / semantic 50 / guard 6 en el dataset):
predicción — L2c gana en `lookup`, pierde en `semantic` (limitación §5.2 de "Is Grep All
You Need?" medida en nuestro corpus). Cero datos nuevos.

**6.3 Costo (P3).** Ingesta L2c ms y 0 tokens de embeddings vs vector (16,0k → 103,8k
tokens; 154 → 769 s en D16). Opcional: L2c sobre `document_corpus_size_060_01` y `_200_01`
(precisión ya 100 % con vector → esperar señal de costo/tiempo, no de accuracy).

**6.4 Opcional (½ día, solo si L2c cierra antes del 16-ene).** `L2a-files`: L2a sobre
`FileMemoryBackend` usando `retrieve()` literal (§2) → completa el 2×2. Si no, citar la
medición BM25 offline de `CORPUS_VALIDITY.md §3.3`.

**6.5 No se corre.** Multi-modelo, ablación de `max_tool_calls`, réplica L0–L4 del paper,
suite completa de 33 escenarios, celdas nuevas.

---

## 7. Archivos a tocar

| Archivo | Cambio |
|---|---|
| `agents/level_2_episodic_rag/backends/files.py` | **nuevo** — `FileMemoryBackend` (§2) |
| `agents/level_2c_file_dci/{__init__,graph}.py` | **nuevo** — grafo `agent_turn → append`, loop acotado, 3 tools (§3) |
| `agents/__init__.py` | registro + `LEVEL_ALIASES["2c"]` |
| `configs/prompts.yaml` | **nuevo** `agentic_files` (§1) |
| `run.py` | `_resolve_backend_choice` acepta `files`; `_build_memory_backend` con `files` sin embedder |
| `scripts/dci_report.py` | **nuevo** — capa 2 offline (§5) |
| `tests/test_l2c_file_backend.py`, `tests/test_l2c_graph.py` | **nuevos** — espejo de `test_l2b_*` + capa 2 del script |
| `tests/test_harness_m5.py` | `test_only_l2b_supports_the_tool_loop` → set con L2c |
| `SPEC.md` §4 (fila L2c + nota de ejes), README (Roadmap/Estructura) | documentación |
| `notes/2027-01-xx_l2c_dci.md` | resultados + limitaciones |

**No se toca:** `_format_memory_block`, `agentic_retrieval`, política de
`core/metrics.py`, CSV, `VectorMemoryBackend`, corpus, YAMLs.

---

## 8. Criterios de aceptación

- [ ] `pytest -q` verde; `--level 2c` resuelve a `level_2c_file_dci` y `--level 2` sigue resolviendo único.
- [ ] Un `results.json` L2a pre-existente valida contra el esquema sin campos nuevos en cero (no-regresión, como L2b).
- [ ] Turno con 3 llamadas → `retrieval_call_count == 3`; `must_retrieve_chunk` matchea chunks de la llamada 1 y de la 3 (unión).
- [ ] `list_files` no satisface un pin; `search_files`/`read_file` sí; patrón vacío registrado sin tocar el store.
- [ ] `--max-tool-calls 3` corta el loop con `tool_call_cap_hit=True` y mensaje de presupuesto agotado.
- [ ] `scripts/retrieval_recall.py`, `difficulty_report.py` y `lr_report.py` no se rompen con los runs L2c.
- [ ] Smoke test: `document_needle_01` y `document_prevalence_trap_01` con ≥1 tool call y 1 celda respondida.

---

## 9. Lo que NO hay que hacer

- No implementar L3/L4 ni CRUD (append-only; L3 lo resuelve).
- No editar `agentic_retrieval` ni `_format_memory_block` (rompe comparabilidad/prefix-cache).
- No meter BM25/embeddings/regex dentro de las tools (la afirmación "retriever-free" se cae).
- No agregar columnas al CSV ni cambiar la política D1–D3 de `retrieval_recall`.
- No chunkear distinto ni almacenar documentos enteros (rompe pines `_c\d` y comparabilidad).
- No replicar la ablación L0–L4 del paper ni los scaffolds Lite/CC.
- No refactors del arnés: solo adiciones compatibles.

---

## 10. Cronograma y gates (defensa marzo 2027)

| Fecha | Entregable | Gate |
|---|---|---|
| **Vie 19-dic** | este plan congelado | — |
| **22-dic → 2-ene** (fiestas, baja intensidad) | `FileMemoryBackend` + tools + tests unitarios (sin API) | — |
| **5 → 9-ene** | `graph.py` L2c + registro/CLI + smoke test | **go/no-go (9/16-ene)**: ≥1 tool call y 1 celda respondida |
| **12 → 16-ene** | corridas pareadas L2a/L2b/L2c en las celdas de §6.1 | — |
| **19 → 23-ene** | `scripts/dci_report.py` + `notes/2027-01-xx_l2c_dci.md` + SPEC/README | **resultados congelados** |
| **26-ene → 27-feb** | escrito: related work DCI + capítulo L2c + limitaciones + capítulos previos | — |
| **2 → 13-mar** | slides (escalera, 2×2, tabla por celda, costo, limitaciones), ensayo, buffer | — |

**Regla de corte**: si el gate de enero no se cumple, L2c se escribe como *diseño +
predicciones falsables + trabajo futuro* (las §0–§5 ya son el diseño) y no se corre nada.

**Limitaciones a declarar en el escrito**: probes literales (identificadores visibles:
`VAULT-11`, `QCT-8N6P-3304`) → DCI favorecido por diseño; un solo modelo; harness fijo
(validez interna, no comparable con Lite/CC); cap 3 vs 300 turnos; corpus chunkado a 1200
chars; nombres de `doc_id` semánticos visibles vía `list_files`; el cap de 20k no liga en
el corpus actual; la regla content-only de L2a/L2b no aplica al retorno de tools.

