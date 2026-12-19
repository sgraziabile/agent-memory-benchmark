# Ancla externa — LongMemEval

> **Status:** 🟡 contrato congelado (2026-12-19) — importador, exportador, juez y
> reporte implementados y testeados offline; corridas pendientes.
> **Origen:** pedido de dirección: anclar el harness a un benchmark de memoria
> externo consolidado, además de expandir L2c.
> **Relacionado:** [`l2c-dci-plan.md`](l2c-dci-plan.md) (calendario de tesis),
> `README.md` § *External anchor — LongMemEval*.

## 0. Qué es y por qué LongMemEval

LongMemEval (Wu et al., ICLR 2025, arXiv:2410.10813, **MIT**; HF
`xiaowu0162/longmemeval-cleaned`): 500 preguntas sobre historiales de chat con
timestamps. Habilidades: extracción (single-session-user 70 · assistant 56 ·
preferencia 30), multi-sesión 133, temporal 133, **knowledge-update 78**,
**abstención 30** (`*_abs`). Versiones: `oracle` (sólo sesiones de evidencia,
15,4 MB), `s_cleaned` (~115k tok/pregunta, 277 MB), `m_cleaned` (2,7 GB).
Cada ítem trae `answer_session_ids` y `has_answer` por turno → mapean a los pines
de retrieval del harness.

LoCoMo (ACL 2024, **CC BY-NC 4.0**) queda como segundo ancla (fase 2): es la
tabla más citada en papers de memoria, pero su grading es F1 de superficie y no
tiene categoría de actualización de conocimiento.

## 1. Contrato implementado

| Pieza | Contrato |
|---|---|
| `run.py --dataset-dir DIR` | Escanea otra raíz de escenarios; mismo CLI, matriz, telemetría y exports. Default `datasets/conversations`. |
| `scripts/import_longmemeval.py` | 1 YAML por instancia (`lme_<variant>_<question_id>`); historia → `documents:` (1 transcript `_transcripts/<sha1>.md` por sesión, con `Date:` en el header y roles `user:`/`assistant:`); 1 probe `user`; pines `must_retrieve_chunk` desde `answer_session_ids` (valor `doc_sess_<sid>__`, delimitador anti-colisión; **omitidos en `_abs`**); `--limit/--stratify question_type/--seed`; `--no-pins`; `_manifest.json`. |
| `scripts/export_hypotheses.py` | `results.json` → `<out>/hypotheses_<level>__<model>__<prompt>.jsonl` (`{question_id, hypothesis}`) + `.meta.json`; join por manifest (escenario ajeno = error duro); turno `error` → hipótesis vacía; duplicados → timestamp más nuevo. |
| `scripts/judge_longmemeval.py` | Plantillas oficiales de `evaluate_qa.py` (copia textual, MIT); veredicto `'yes' in respuesta.lower()`; juez = bloque `judge:` de `configs/models.yaml` (`id` + `provider` + `temperature`) resuelto por `core.model_factory`; log `<hyp>.eval-results-<judge>` con `autoeval_label`; `--resume` por defecto, `--fresh`, `--limit`. |
| `scripts/longmemeval_report.py` | Une log del juez + `results.json` + manifest; filas por `(nivel, modelo, prompt) × bucket` (question_type, `abstention`, `ALL`); columnas: n, judged, accuracy, retrieval_recall (+n), avg_context_tokens, avg_latency_ms, tokens, cost_usd, error_turns; `--csv`. |
| `configs/models.yaml` | Bloque `judge:` con `provider: nanogpt` (necesario para componer `nanogpt:qwen/qwen3-235b-a22b`). |

Datos y artefactos grandes: `datasets/external/{raw,scenarios,upstream}/` están
gitignored; todo es rebuildable con los scripts.

## 2. Protocolo de corridas (celdas pre-registradas)

- Variante: `oracle` 500 (ancla). `s_cleaned` con submuestra estratificada queda
  fuera del camino crítico (decidir tras medir el cold-embed).
- Modelo `deepseek-v4.1-flash`; prompt `baseline_react`; embeddings
  `qwen3-embedding-0.6b`; `chunk_size=1200`, `chunk_overlap=200`.
- Niveles `--level 0,1,2` pareados en una misma invocación (mismo dir de resultados).
- Armas L2a: `--top-k 5` (principal) y `--top-k 10` (sensibilidad al presupuesto de
  contexto; una sesión de evidencia promedia ~14,3k chars ≈ 12 chunks).
- Control causal: `--level 2 --no-documents` sobre un subconjunto.
- Presupuesto: oráculo ≈ 13,2M chars / ~3,3M tokens; cold-embed único con
  `--embed-cache` (content-addressed).

Comandos: README § *External anchor — LongMemEval*.

## 3. Log de desvíos de fidelidad

- Historia como `documents:` (no hay rol `assistant` en `ConversationTurn`; la
  ingesta debe ser sin LLM; L0/L1 ignoran los documentos con warning = baseline
  amnésico legítimo).
- Prompt del harness (`baseline_react`) en lugar de las plantillas oficiales de
  *reading*.
- Métrica de retrieval propia (evidencia-sesión, document-level, `top_k` en
  chunks) ≠ Recall@k/NDCG@k oficiales; abstención fuera de pines (regla oficial).
- Eje de presupuesto comparable = `retrieved_context_tokens`.
- Juez `minimax-m3` (registry key, temp 0; 2026-12-19: reemplaza a
  `qwen/qwen3-235b-a22b`, retirado por NanoGPT con 410 `model_retired`) con
  plantillas oficiales; registrar la versión del juez en la nota.
- Submuestreo estratificado `seed 42` registrado en `_manifest.json`.

## 4. Aceptación

- [ ] `pytest tests/ -q` verde.
- [ ] Smoke real: 1 escenario `lme_oracle_<id>` L0 y L2 → export → judge → log con `autoeval_label`.
- [ ] Oráculo 500 × L0/L1/L2a, k=5 y k=10 → JSONL, eval logs y report CSV.
- [ ] `notes/2027-01-xx_external_anchor_longmemeval.md` con tabla por habilidad,
      costo/latencia y limitaciones.
- [ ] README/SPEC actualizados.

## 5. Fases posteriores

- `scripts/import_locomo.py` (CC BY-NC; cat 5 adversarial con `adversarial_answer`;
  F1 oficial o juez).
- Submuestra `s_cleaned` (los filler sessions se comparten entre preguntas y la
  caché de embeddings es por hash de contenido → medir con 5 instancias primero).
- Brazos L2b/L2c con el mismo protocolo (`--max-tool-calls 3`).
