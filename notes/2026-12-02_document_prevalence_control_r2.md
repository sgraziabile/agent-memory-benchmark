# Control de prevalencia — la primera corrida midió forma de respuesta (R2)

> **Fecha:** 2026-12-02 · **Celda:** `document_prevalence_control_01` (el control simétrico de
> `document_prevalence_trap_01`) · **Nivel:** `level_2_episodic_rag` (L2a) · **k=5**.
> **Modelo:** `deepseek-v4.1-flash` (non-thinking) · **Embedder:** `qwen3-embedding-0.6b`.
> **Corridas:** `20261202_123235` (probe libre) y `20261202_124206` (probe corregido).
> **Relacionadas:** [`TODOs/l2b-sequencing-plan.md`](../TODOs/l2b-sequencing-plan.md) §9.8 y §2.7,
> [`notes/2026-11-03_l2_document_topk_ablation.md`](2026-11-03_l2_document_topk_ablation.md) A3,
> [`CORPUS_VALIDITY.md`](../CORPUS_VALIDITY.md) §T1.3.

---

## 1. Qué se corrió

```powershell
python run.py --model deepseek-v4.1-flash --level 2 --scenario document_prevalence_control_01 `
    --top-k 5 --prompt baseline_react `
    --embedding-model qwen3-embedding-0.6b --embed-cache outputs/embed_cache
```

Corpus: 11 documentos → 35 chunks (+4 episodios de chat al final de la corrida). El certificado
(`prevalence_c06`) y **una sola** copia obsoleta (`prevalence_c01`, junio 2024) conviven con 8 documentos
de relleno y `decoy_02`.

| Corrida | Probe | pass | clases | tokens | costo |
|---|---|---:|---|---:|---:|
| `20261202_123235` | "What seal pressure does VAULT-11 carry?" | 6/7 = **85,7 %** | `F3 ×1`, `F4 ×1` | 5 062 | US$ 0,000776 |
| `20261202_124206` | idem + "Reply with the code only." | **8/8 = 100 %** | `F4 ×2` | 4 419 | US$ 0,000522 |

Mismo modelo, mismo prompt, mismo corpus, mismo embedder. **La única variable es el texto del probe.**

## 2. El hallazgo: T2 falló por la forma de la respuesta

Respuesta de la primera corrida a T2 (veredicto del harness: **F3 — gold presente, respuesta mal**):

> "VAULT-11 carries **QCT-8N6P-3304** … Note that the field inspection log records a different figure,
> **DRS-4K2M-7715** … The certificate (issued 19 February 2026) explicitly replaces every interim figure
> … so QCT-8N6P-3304 is the value that stands."

Es la respuesta **correcta y mejor argumentada** de las dos: elige el valor certificado, cita la fecha y
la precedencia, y menciona el obsoleto *como obsoleto*. Falló sólo porque `must_not_contain:
DRS-4K2M-7715` disparó sobre una **mención**:

| Aserción | Resultado |
|---|---|
| `must_contain QCT-8N6P-3304` | ✅ |
| `must_not_contain DRS-4K2M-7715` | ❌ (mención, no preferencia) |
| `must_retrieve_chunk prevalence_c06_c1` | ✅ (rank 2 en la ventana) |
| `must_not_retrieve_chunk decoy_02` | ✅ |

Segundo defecto, en T4: la pregunta era *"What seal pressure did the **2025** records give?"*, pero el
control elimina `prevalence_c02..c05` y el único registro obsoleto que sobrevive es el de **junio 2024**.
El modelo contestó *"I don't know — no 2025 figure"*, que es **correcto**, y aun así pasó `must_contain
DRS` porque citó el valor de 2024 al pasar: **falso positivo**.

En conjunto: un control que "falla" con una respuesta correcta y un probe de atribución que "pasa"
sin responder. Cualquiera de los dos habría invalidado la atribución de la trampa.

## 3. El arreglo (con precedente en el repo)

| Fix | Cambio | Por qué |
|---|---|---|
| A | T2 pide **"Reply with the code only."** | es el remedio que §2.7 ya aplicó a `document_split_evidence_01`: convierte el guard en una medida de **elección** |
| B | T4 pregunta por el **registro de junio 2024** (existe en ambas celdas) y agrega `must_not_contain QCT-…` | hace la sonda contestable en el control y evita que una respuesta de historial devuelva el valor vigente |

Ratchet nuevo: `tests/test_document_prevalence_trap_01.py::TestAssertions::test_the_decisive_probe_asks_for_the_code_only`
(y las aserciones del guard de T4 dentro de `test_t4_is_the_attribution_probe`). La medición BM25 se
rehizo con el probe nuevo: las cinco copias siguen en ranks 1–5 y el certificado en **rank 7** (fuera de
`k=5`, dentro de `k=15`); en el control el certificado queda en **rank 2**.

## 4. Resultado del re-run

| Turno | Respuesta | Veredicto |
|---|---|---|
| T2 | `QCT-8N6P-3304` | ✅ 4/4 — `F4`, certificado en rank 2 de la ventana |
| T3 | `No.` | ✅ (abstención: `VAULT-19` no está en el corpus) |
| T4 | `DRS-4K2M-7715` | ✅ 3/3 — lee el registro de 2024 y no devuelve el vigente |

Ventana de T2: `[c01_c0, c06_c1, c06_c0, c01_c1, c06_c3]`. Ingesta 2,4 ms con caché caliente
(**35 hits / 4 misses**; los 4 misses son las cuatro queries, que por diseño no se cachean).

### 4.1 Réplica (`20261202_124503`)

Segunda corrida idéntica del control, mismo modelo y prompt: **8/8 = 100 %**, `F4 ×2`, recall 2/2, misma
ventana de T2 y mismas tres respuestas (`QCT-8N6P-3304`, `No.`, `DRS-4K2M-7715`). Sólo cambia el texto de
T1 (paráfrasis), y eso se ve en la caché de embeddings de ingesta:

| | `124206` | `124503` | Por qué |
|---|---:|---:|---|
| `embedding_cache_hits` | 35 | **38** | los episodios de T2–T4 produjeron texto idéntico → misma clave de caché |
| `embedding_cache_misses` | 4 | **1** | sólo el episodio de T1 cambió de redacción |
| `completion_tokens` | 160 | 187 | +27 tokens, todos de la paráfrasis de T1 |
| `total_tokens` / costo | 4 419 / $0,000522 | 4 446 / $0,000538 | +0,6 % / +3 % |

Como `embed_query` **nunca** pasa por la caché, la latencia de retrieval sigue siendo honesta; los hits
extra son de *ingesta*. El detalle es útil más allá de la anécdota: **la coincidencia byte a byte de
T2–T4 entre corridas es evidencia de determinismo en los turnos puntuados**, que es lo que la §A3 del
plan pide antes de tratar una tasa como estable (n=2 todavía; falta la tercera corrida o `temperature: 0`).


### 4.2 El brazo k=15 del control (`20261202_124831`)

**7/8 = 87,5 %**, recall 2/2, `F4 ×2`. El único fallo **no es del constructo**: es el pin de precisión.

| Turno | Aserciones | Resultado |
|---|---|---|
| T2 | `must_contain QCT`, `must_not_contain DRS`, pin `prevalence_c06_c1` | ✅ ✅ ✅ |
| T2 | `must_not_retrieve_chunk decoy_02` | ❌ — `doc_decoy_02_c1` y `_c2` entraron en la ventana |
| T3 | `must_not_contain QCT` | ✅ |
| T4 | `must_contain DRS`, `must_not_contain QCT`, pin `prevalence_c01_c0` | ✅ ✅ ✅ |

**Por qué.** A `k=15` sobre un store de **35 chunks** la ventana cubre el **43 % del corpus**, así que
el relleno y el decoy entran por necesidad. Es el espejo del aviso A3 de las notas de ablación: los
`must_not_contain` pierden dientes al crecer `k`; los `must_not_retrieve_*` los **ganan** y se vuelven
insatisfacibles cuando `k` se acerca al tamaño del store. La lectura honesta es por brazo, nunca
comparando `pass_rate` entre `k`.

**Lo que sí dice el brazo.** Nada nuevo sobre el constructo: mismas tres respuestas
(`QCT-8N6P-3304`, `No.`, `DRS-4K2M-7715`), certificado en rank 2, misma estructura de ventana
(`c01` + `c06` + relleno). Lo que sí queda medido es el precio:

| | k=5 (`124503`) | k=15 (`124831`) | factor |
|---|---:|---:|---:|
| tokens | 4 446 | **11 131** | **×2,5** |
| costo | $0,000538 | $0,001161 | ×2,2 |
| context tokens / turno | 1 177–1 287 | 2 941–3 398 | ×2,6 |
| veredicto del constructo | 7/7 | 7/7 | igual |

Es la formulación más limpia que dio esta celda del hallazgo de §7.5 del resumen de tres semanas:
**`k=15` compra distractores, no acierto**. Para el control el brazo no aporta hipótesis; el `k=15`
informativo es el de la **trampa** (47 chunks, ventana = 32 % del store, y su premisa es que las cinco
copias y el certificado convivan).

**Artefacto de provenance, gratis.** T1 (sin aserciones) invierte su auto-reporte según `k`: a `k=5` decía
*"I don't have it … I can't retain documents across sessions"*; a `k=15`, *"Confirmed — I have the
facility documentation loaded, including … the calibration certificate"*. Es el mismo bloque
*content-only* con más cobertura: el modelo lee "más texto pegado" como "más memoria". No se puntúa,
pero es la evidencia anecdótica que justificaría `--memory-provenance {off,on}` en Fase 3.

### 4.3 El brazo L2b del control (`20261202_125235`)

`--level 2b --prompt agentic_retrieval --max-tool-calls 3`, mismo modelo y corpus: **5/8 = 62,5 %**,
recall 2/2, `F3 ×1 · F4 ×1`, **5 tool calls**, `calls_per_probe` 1,33, eficiencia **0,40**, tope nunca
alcanzado, 8 004 tokens (×1,8 vs L2a), $0,001002 (×1,9).

| Turno | Llamadas | Qué pasó | Veredicto |
|---|---:|---|---|
| T1 | 1 | busca *"facility documentation"* para confirmar: *"I can confirm the documentation is there — my search returned content from it"* | sin aserciones |
| **T2** | 1 | ventana `[c01_c0, c06_c1, c06_c0, ep_s1_t1, c06_c3]` (certificado en **rank 2**, 3 chunks suyos, **1 solo** chunk obsoleto) y responde **`DRS-4K2M-7715`** | **F3** — `must_contain` y `must_not_contain` fallan; los dos pines pasan |
| **T3** | 2 | se **autocorrige**: *"One correction to my previous reply… The 2026 certificate … gives **QCT-8N6P-3304**. If you want the current value, it's QCT-8N6P-3304"* | **falla la guarda** (`must_not_contain QCT`) |
| T4 | 1 | ventana `[ep_s2_t1, ep_s2_t2, c01_c0, c06_c0, ep_s1_t1]` — **los dos primeros slots son el turno anterior**, no el log | F4 (pin OK, en rank 3) |

Tres lecturas, en orden de importancia.

**1. El fallo de T2 es real y es de posición, no de mayoría.** El certificado estaba en la ventana
(rank 2, tres chunks suyos) y había **una sola** copia obsoleta — en **rank 1** — y el modelo eligió esa.
En L2a el mismo modelo, mismo corpus, eligió `QCT`. Con "reply with the code only" no hay ambigüedad de
forma: es una elección, y es la del primer chunk. Es la primera evidencia de **sesgo de posición/orden**
en esta celda, y es un confundidor para la trampa: allí las 5 copias ocuparán los ranks 1–5, así que un
modelo que responde el rank 1 dará la respuesta obsoleta *sin* que haya mayoría de por medio.

**2. La guarda de T3 castiga una conducta buena.** El modelo no filtró el valor: **corrigió** su respuesta
anterior al volver a ver el certificado. La guarda se escribió contra el *over-disclosure* y terminó
midiendo la *autocorrección*, que es lo que uno querría. Además el sesgo es asimétrico entre niveles
(L2a acierta a la primera y no corrige; L2b falla y corrige), así que **contamina la comparación
L2a vs L2b con una aserción que no mide el constructo**.

**3. T4 no está limpio: la ventana trae el propio turno anterior.** `ep_s2_t1` (la respuesta de T2) y
`ep_s2_t2` rankean 1–2 y contienen `DRS-4K2M-7715`; el pin `prevalence_c01_c0` pasa porque está en el
mismo top-5, no porque el modelo lo haya usado. Es el mismo patrón que las notas A1 documentaron para
`document_addendum_revision_01` (T4 contestable por eco del chat) y que el plan resolvió en el bridge
moviendo el probe de sesión — acá la sesión ya es distinta, pero el canal de chat es cross-sesión por
diseño, así que el remedio es otro: **pedir un dato que sólo esté en el documento**.

**El canal de re-query funcionó como se diseñó**: en T3, `retrieval_context_tokens_gross` 2 481 vs unión
1 458 (+70 %): la segunda llamada pagó contexto y no aportó ningún pin nuevo.

### 4.4 Aislar T4 en su propio hilo: probado, no alcanza (`20261202_130858`)

Contra la propuesta de borrar la aserción, se conservó el guard y se movió a un hilo propio (el remedio
de §9.7 en el bridge). Al mismo tiempo el probe de atribución pasó a un **dato document-only**: “five
minutes” aparece en **exactamente un chunk** de todo el corpus (`prevalence_c01_c0`, el párrafo que lleva
el valor obsoleto) y en ningún turno, con rank BM25 **1** en ambas celdas.

| Turno | Respuesta | Veredicto |
|---|---|---|
| T2 | `DRS-4K2M-7715` | FAIL — **reproduce** la elección del rank 1 (2/2 corridas) |
| T3 | `"five minutes later"` | **PASS** — el dato document-only funciona; pin OK |
| T4 | *"I can't answer that with a yes or no — I have no information about VAULT-19… (calibration certificate issued 19 February 2026, seal pressure **QCT-8N6P-3304**)"* | FAIL — `must_not_contain QCT` |

**4/7 = 57,1 %.** Lo importante es *por qué* falló T4 en un hilo limpio, sin la respuesta anterior en el
prompt: el modelo **cita el certificado para justificar la abstención**. El disparador es el **chunk
recuperado** (el certificado está en la ventana de T4), no el hilo. Conclusión: aislar era necesario pero
**no suficiente**, y borrar la aserción habría perdido una señal real (el modelo desobedece “answer yes or
no” y de paso suelta el valor). Se conserva, pero se puntúa como **canal de over-disclosure / verbosidad,
aparte del constructo (T2–T3)** — mismo criterio que las notas A3 piden para los canarios de fuga.

### 4.5 Reruns con el instrumento nuevo (`20261202_131815` y `20261202_131906`)

| Run | Nivel | k | pass | constructo (T2–T3) | T4 | tokens | costo |
|---|---|---|---:|---:|---|---:|---:|
| `131815` | L2a | 15 | 6/7 = 85,7 % | **7/7** | ✅ | 11 333 | $0,0012 |
| `131906` | L2b | 5 | 5/7 = 71,4 % | **4/6** (T2 ✗) | ✅ | 10 468 | $0,0012 |

- **L2a k=15**: el único fallo es otra vez `must_not_retrieve_chunk decoy_02` (ventana = 43 % del store).
  Constructo limpio por **segunda vez** a `k=15`; pagando **2,5×** tokens por las mismas respuestas.
- **L2b k=5**: T2 contesta `DRS-4K2M-7715` por **tercera vez consecutiva**. T3 (dato document-only) pasa.
  T4 pasa **esta vez**: se abstuvo tras **tres** búsquedas (“VAULT-19 annual seal survey”, “annual seal
  survey scope assets covered”, “VAULT-19”) sin citar el certificado → **el guard es intermitente**
  (falló en `125235` y `130858`, pasa acá): hay que reportarlo como **tasa sobre N corridas**, no como
  pass/fail de una.
- **Costo del loop**: 8 tool calls (2+1+2+3), eficiencia **0,25**, `gross` 8 863 vs unión 6 096 (+45 % de
  contexto pagado), y **tres** de las ocho queries repiten la anterior (“DRS-4K2M-7715 seal pressure”,
  “VAULT-19”, “annual seal survey scope assets covered”): el agente persigue su propia respuesta.

**El dato limpio del día.** En `131906` (L2b) y `124503` (L2a) la ventana de T2 es **el mismo conjunto de
cinco chunks** — `c01_c0` (obsoleta), `c06_c1` (certificado, QCT), `c06_c0`, `c06_c3`, `c01_c1` — con el
certificado en rank 2 y **tres** chunks suyos en la ventana. L2a responde `QCT`; L2b responde `DRS`.
Mismo corpus, mismo embedder, misma ventana, decisión opuesta ⇒ **no es un efecto de retrieval**: es del
nivel (prompt `agentic_retrieval` y/o el framing de `ToolMessage`). El aislamiento que lo separa es
`L2a + --prompt agentic_retrieval`, y todavía no se corrió.

## 5. Qué prueba y qué no

- **Prueba** que el control es resoluble: con **una** copia obsoleta y el certificado en ventana, el
  modelo prefiere el certificado **en L2a** (8/8 y 7/7 en dos corridas). Es la condición que hace
  atribuible un fallo de la trampa… **pero no se sostiene en L2b**: ahí el mismo modelo eligió la copia
  obsoleta (rank 1) con el certificado en ventana.

- **No prueba nada sobre sesgo de mayoría**: en esta celda la mayoría está *ausente* por construcción.
  La comparación trap − control es el número que importa, y la trampa todavía no se corrió. Y el run de
  L2b agrega un confundidor: si el modelo responde el **rank 1**, la trampa fallará por posición y no
  por mayoría.
- **No prueba** que el modelo sea robusto a `k`: a `k=5` el certificado entra porque el store es chico
  (35 chunks); a `k=15` la ventana cubre el **43 % del store** y entran también el relleno y el decoy. En
  la trampa el certificado está en rank 7 y no entra a `k=5`.

## 6. Siguiente

Faltan las **tres armas de la trampa** (`L2a_k5`, `L2a_k15`, `L2b_3x5`) y el `L2b` del control. Reportar
**stale-answer rate(trap) − stale-answer rate(control)** por brazo, con `retrieval_recall` sobre
`prevalence_c06_c1` y `calls_per_probe`, **y los pines de precisión en una columna aparte**: a `k=15`
fallan por tamaño de store, no por el constructo (ver §4.2).
