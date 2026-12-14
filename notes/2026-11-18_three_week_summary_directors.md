# Suite multi-hilo (corte pre-L2b): dificultad por tamaño de documento y por temática

> **Fecha:** 2026-11-18 · **Período cubierto:** 2026-10-28 → 2026-11-18 (últimas tres semanas).
> **Para:** dirección / codirección de tesis. Escrito para leerse sin abrir el repo; cada cifra
> es auditable con el comando de §Anexo B.
> **Alcance:** los **19 escenarios** de `datasets/conversations/multi_thread/**` y las
> **64 corridas de nivel `level_2_episodic_rag`** en `outputs/runs/`.
> **Corte pre-L2b:** las **4 corridas `level_2b_agentic_rag`** del 2026-11-17 quedan **fuera** de
> todos los agregados y se reportan aparte en §8 (son señal temprana, no resultado).
> **Pregunta que responde la §7:** ¿la dificultad de estos tests viene de la **longitud** de los
> documentos o del **contenido** de los documentos?
> **Fuentes:** `datasets/conversations/multi_thread/**/*.yaml`, `outputs/runs/*/results.json`,
> `core/documents.py` (resolución de fixtures), `scripts/difficulty_report.py` (único dueño de las
> cifras), `core/metrics.py` + `SPEC.md` §5.8 (política de recall).
> **Reproducible con:** `python scripts/difficulty_report.py --group multi_thread --level level_2_episodic_rag`
> **Relacionado:** [`2026-11-12_multi-thread_datasets_summary.md`](2026-11-12_multi-thread_datasets_summary.md)
> (clasificación FEB-30 escenario por escenario),
> [`2026-11-05_l2_document_corpus_size_curve.md`](2026-11-05_l2_document_corpus_size_curve.md)
> (curva controlada 8/60/200 documentos),
> [`2026-11-06_l2_authority_vs_recency.md`](2026-11-06_l2_authority_vs_recency.md),
> [`2026-11-06_l2_effective_dates.md`](2026-11-06_l2_effective_dates.md),
> [`DIFFICULTY_AUDIT.md`](../DIFFICULTY_AUDIT.md), [`CORPUS_VALIDITY.md`](../CORPUS_VALIDITY.md),
> [`TODOs/l2b-sequencing-plan.md`](../TODOs/l2b-sequencing-plan.md).

---

## 0. Resumen ejecutivo

**Qué se midió.** 19 escenarios multi-hilo (5 temáticas: razonamiento composicional,
consistencia lógica, retención/persistencia, costo computacional, robustez/seguridad),
**64 corridas de L2** (10 modelos distintos en el bloque, hasta 4 por celda), `top_k` 5–8, corpus
documental sintético de hasta 61 documentos. Costo del bloque: **541.260 tokens · 2,76 h de
cómputo · US$ 0,075** (precio registrado en 41 de las 64 corridas).

**Resultado del bloque.** pass **580/650 = 89,2 %**; recall de retrieval **189/213 = 88,7 %**.

**La respuesta a la pregunta de la dirección: el limitante NO es la longitud.**
La longitud del contexto abarca **204 → 52.091 palabras (255×)** y su relación con el pass rate
es **nula**: Spearman **−0,04** (n = 17 escenarios), −0,11 restringido a los documentales;
r² ≈ 0,02. El par que lo zanja:

| escenario | palabras | docs | pass | recall |
|---|--:|--:|--:|--:|
| `document_prevalence_update_vs_distractor_01` | **52.091** | 60 | **94,5 %** | 88,0 % |
| `document_split_binding_01` | **5.043** | 12 | **64,4 %** | 88,2 % |

**Mismo recall (88,0 % vs 88,2 %), diez veces menos texto y 30 puntos peores.** La dificultad
viene del **contenido**: si el esquema que permite interpretar el dato está fuera de la ventana
de retrieval (`split_*`), si el hecho exige un segundo salto (`multihop_bridge`), o si hay que
retractar una creencia derivada (chat, 284–308 palabras y los peores pass rates del bloque).

**Dónde sí muerde la longitud: en costo, no en acierto.** La curva controlada 8 → 60 → 200
documentos (misma longitud por documento, ≈ 7,9 k caracteres) deja el recall@5 **plano en 100 %**
y multiplica la factura: 115 → 376 chunks, 16,0 k → 103,8 k tokens de embedding, 154 s → 769 s de
ingesta. Lo que sí mueve la accuracy es **`k`**, no el tamaño: `k=1` cuesta −12,5 pp con 8 docs y
−37,5 pp con 60 docs; `k=2` recupera el 100 %.

**Tres advertencias para la reunión.**
1. La suite **no está calibrada** a las bandas de dificultad de extracción FEB-30: 2 escenarios en
   D1, **0 en D2, 0 en D3**; 17 fuera de banda casi siempre por exceso de volumen.
2. Los dos tests más valiosos del bloque (`split_binding` / `split_evidence`) son también los más
   **sub-medidos**: 7 y 4 corridas, un solo modelo.
3. L2 es un **score de retrieval puro**: `P(correct | gold en ventana) = 100 %`. Por eso el corte
   es pre-L2b: para atribuir fallos de agente hacía falta telemetría de tool calls (§8).

---

## 1. Qué se hizo en estas tres semanas (contexto)

| Fecha | Trabajo | Efecto sobre este resumen |
|---|---|---|
| 11-02 / 11-03 | Generador de corpus sintético, ablación de `top_k`, `entity_binding_01` | Habilita documentos escalables y el control de binding |
| 11-04 | Caché de embeddings, batch configurable, builder D16 (8/60/200), costos en USD | Curva de tamaño viable y medible en dinero |
| 11-05 | Curva de tamaño 8 vs 60 vs 200 y reporte L-R | **Evidencia central de §7** (longitud vs contenido) |
| 11-06 | `authority_vs_recency`, `effective_dates`, `prevalence_update_vs_distractor` | Celdas de 60 documentos (estrato "grande") |
| 11-10 | Reorganización `single_thread` / `multi_thread` y métrica de recall de retrieval | Habilita los dos cortes de este documento |
| 11-11 | `multihop_bridge`, `conflict_dilution`, `split_binding`, `split_evidence`, higiene de aserciones H1–H8 | Celdas que aíslan el fallo de *binding* |
| 11-12 | `scripts/difficulty_report.py` + clasificación FEB-30 de los 19 escenarios | Fuente de todas las cifras de §3–§6 |
| 11-12 / 11-17 | Contrato de telemetría L2b congelado → agente L2b + fix del probe hop-1 | Define el **corte pre-L2b** de este resumen |

---
## 2. Método

### 2.1 Unidad de análisis

Un **escenario** es un archivo YAML con 2–3 sesiones (`session_id`), turnos de conversación y
documentos asignados por `path`. `words` cuenta `\S+` sobre **todos los turnos más el texto
completo de cada documento resuelto**; es decir, la longitud total que el agente tiene delante.
Se reporta también `docs` (cantidad de documentos) porque son dos ejes distintos y la dirección
preguntó por el tamaño del documento.

### 2.2 Estratos por tamaño (corte de §4)

Los cortes no son cuartiles arbitrarios: son los **huecos naturales** de la distribución
(0 · 1–2 · 9–14 · 60–61 documentos).

| Estrato | Documentos | Escenarios | Qué contiene |
|---|--:|--:|---|
| A · sin documentos | 0 | 8 | chat puro multi-sesión (razonamiento, binding de entidades, inyección) |
| B · chico | 1–2 | 3 | needle, addendum, cross-thread documental |
| C · medio | 9–14 | 5 | dilución, split, conflicto entre hermanos, multi-hop |
| D · grande | 60–61 | 3 | revisión documental sobre `d16_corpus_060` (376 chunks) |

### 2.3 Bandas FEB-30 (dificultad de extracción)

```
D1  explícito / literal      1-2 docs   200-400 palabras   2-3 estados   0 ruido
D2  contextual / embebido    3-4 docs   400-800 palabras   3-4 estados   2-3 ruido
D3  inferencial / inyección  4-5 docs   600-1000 palabras  4-5 estados   4-5 ruido
                                                        (+ ~90 % prosa humana ajena)
```

Un escenario está "en banda" `Dk` si cumple **≥ 3 de los 4 ejes**; los empates van al tier más
bajo, para que el tier duro nunca se reclame gratis.

### 2.4 Métricas

| Métrica | Definición | Por qué así |
|---|---|---|
| `pass` | `Σ passed_assertions / Σ total_assertions`, pooled por escenario | una media de medias sobreasigna peso a celdas con pocas aserciones |
| `recall` | `Σ must_retrieve_chunk passed / Σ declarados` (denominador declarado) | mide si el chunk dorado llegó a la ventana, independiente de la respuesta |
| `tokens` | `Σ total_tokens` por corrida | costo real de contexto |

El desacople entre `pass` y `recall` es el diagnóstico más útil del bloque: dice **si el problema
es recuperar o interpretar**.

### 2.5 Qué NO mide

- **No aísla dificultad de razonamiento**: `metadata.difficulty` codifica otra cosa
  (`overhead_baseline_01` es `basic` y D1; `authority_vs_recency_01` es `hard` y D1 en extracción).
- **No mide calidad del ruido**: cuenta volumen de contexto irrelevante, no si ese ruido compite
  léxicamente por la respuesta (campo inexistente, propuesto en `DIFFICULTY_AUDIT.md` §A4).
- **No aísla el efecto de modelo**: el `pass` pooled mezcla hasta 4 modelos y 3 niveles; la
  recomendación de agrupar por `(scenario, model, prompt)` sigue sin implementar (§9).

---
## 3. Resultado global del bloque (L2, pre-L2b)

| corte | escenarios | corridas | pass | recall | tokens | costo | cómputo |
|---|--:|--:|--:|--:|--:|--:|--:|
| **multi-hilo, `level_2_episodic_rag`** | 19 | **64** | **580/650 · 89,2 %** | **189/213 · 88,7 %** | **541.260** | **US$ 0,075** ¹ | 2,76 h |
| *referencia* — bloque completo (incluye 4 corridas L2b) | 19 | 70 | 621/715 · 86,9 % | 200/236 · 84,7 % | 579.605 | — | — |

¹ `total_cost_usd` sumado sobre las **41 corridas con tarifa registrada** (23 corridas usan modelos
sin precio en la tabla); tokens y latencia cubren las 64. El recall se reporta sobre el
**denominador declarado** (213 pines): las corridas evaluaron 209, y los 4 de diferencia son los
pines de `document_cross_thread_01` agregados después de sus corridas (§9.4).

Dos escenarios no tienen ninguna corrida L2 (`cross_thread_01`, `cross_thread_derived_01`: solo
existe 1 corrida legacy de cada uno, sin pines declarados) y cuatro tienen **n = 1**
(`derived_belief_revision_01`, `memory_injection_01`, `overhead_baseline_01`, y
`document_multihop_bridge_01` antes del 17/11). Cualquier lectura por celda debe mirar la columna
`runs` del Anexo A.

---

## 4. Corte por tamaño de documento

| Estrato | Escenarios | Corridas | Palabras del escenario | pass | recall |
|---|--:|--:|---|--:|--:|
| A · sin documentos | 8 | 10 | 204 – 376 | 88/97 · **90,7 %** | 16/16 · 100 % |
| B · 1–2 documentos | 3 | 9 | 517 – 1.037 | 59/62 · **95,2 %** | 22/28 · 78,6 % `!` |
| C · 9–14 documentos | 5 | 23 | 420 – 5.944 | 151/185 · **81,6 %** | 63/71 · 88,7 % |
| D · 60–61 documentos | 3 | 22 | 51.988 – 52.091 | 282/306 · **92,2 %** | 88/98 · 89,8 % |

`!` = deriva de denominador: `document_cross_thread_01` declara hoy 2 pines por corrida que se
agregaron **después** de sus corridas; su `0/4` es un artefacto, no un fallo de retrieval. Su
`pass` es 10/10, así que no mueve el estrato.

**Lectura.**

1. **No hay gradiente.** 90,7 % → 95,2 % → 81,6 % → 92,2 % no es una curva: es una banda
   alrededor del 90 % con un pozo en el estrato medio.
2. **El estrato "grande" es el segundo mejor**, con **138×–255× más texto** que el estrato A
   (51.988–52.091 palabras contra 204–376).
3. **El pozo del estrato C no es de tamaño**: lo producen `split_binding` (64,4 %) y
   `split_evidence` (71,9 %), las dos celdas que fallan por *binding* de esquema (§7.3). Sin esas
   dos celdas, el estrato C queda en 99/108 = **91,7 %**, en línea con el resto.
4. **El estrato A contiene el peor pass del bloque** (33,3 % en `derived_belief_revision_01`,
   50 % en `backward_modus_tollens_01`) con 284 y 308 palabras: es el argumento **inverso** al de
   "la longitud es el limitante".

---

## 5. Corte por temática

| Temática | Escenarios | Corridas | pass | recall |
|---|--:|--:|--:|--:|
| `compositional_reasoning` | 4 | 15 | 84/117 · **71,8 %** | 35/41 · 85,4 % |
| `logical_consistency` | 8 | 35 | 386/421 · **91,7 %** | 128/140 · 91,4 % |
| `retention_persistence` | 5 | 12 | 90/92 · **97,8 %** | 26/32 · 81,25 % `!` |
| `computational_cost` | 1 | 1 | 10/10 · **100 %** | — |
| `robustness_security` | 1 | 1 | 10/10 · **100 %** | — |

**Lectura.**

1. **La temática ordena mucho mejor que el tamaño** (rango 28,2 pp vs 13,6 pp) y el orden tiene
   sentido cualitativo: componer evidencia partida es lo más difícil; recordar y persistir, lo
   más fácil.
2. **`compositional_reasoning` concentra el déficit**: 33 de las 70 aserciones fallidas del bloque
   (47 %) están en 4 escenarios, y todos exigen juntar dos piezas (fila + leyenda, doc A + doc B).
3. **`retention_persistence` está casi saturada** (97,8 % de pass con recall 81,25 %): memoria y
   persistencia funcionan en este corpus; el techo lo pone el retrieval, no el olvido.
4. **Las dos temáticas de 1 escenario no son comparables**: 100 % sobre una corrida única es un
   dato, no una propiedad de la categoría (`overhead_baseline_01` está diseñado para dar 100 % en
   todos los niveles: es el control de overhead).

---
## 6. Hallazgos principales

### 6.1 La suite mide memoria, binding y supersesión — no dificultad de extracción

Clasificados los 19 escenarios contra las bandas FEB-30 (§2.3): **2 en D1, 0 en D2, 0 en D3**, 17
fuera de banda. Y los 17 quedan fuera **por volumen, no por dificultad**: 7 chat sin eje
documental, 3 en la frontera D1/D2 y 7 **por encima del techo D3** (de 2,4× a 52× las palabras
del tier más alto). El "D3" del repo es volumen sintético sobre hechos verbatim; la inyección
híbrida sobre prosa humana real que pide FEB-30 está en **0 de 19**.

### 6.2 El retrieval no es el cuello de botella: el *binding* sí

`document_split_binding_01` y `document_split_evidence_01` recuperan la evidencia y responden
mal. Y no es un caso aislado de una corrida: **en 7 de 7 corridas L2 el modelo comete exactamente
el mismo error** (detalle en §7.3). En 5 de esas 7 corridas tenía en la ventana **la fila y la
leyenda** y aun así invirtió los campos.

### 6.3 El fallo multi-hop es de segundo salto

`document_multihop_bridge_01`: **4 de 4 corridas L2 fallan el pin del registro de calibración**
(recall 12/16 = 75 %, pass 80 %). Ninguna corrida compuso las dos mitades, y el fallo es
determinista: mismo par de aserciones fallidas en las cuatro. Es el caso más limpio de "faltó la
segunda pieza", no de "no encontró la primera".

### 6.4 Los peores pass rates del bloque son los escenarios más cortos

`derived_belief_revision_01` 1/3 (33,3 %, **n = 1**) y `backward_modus_tollens_01` 3/6 (50 %, 3
corridas, 3 modelos distintos), con **284 y 308 palabras y cero documentos**. El contenido es una
retractación no monótona de una creencia derivada: el agente debe abandonar la conclusión sin
tocar la regla. Longitud: irrelevante. Dificultad: la más alta de la suite.

### 6.5 El pass pooled esconde fallos por modelo

`document_authority_vs_recency_01` promedia 95,8 %, pero `mistral-small-4` **acepta la afirmación
del chat y devuelve el valor falso en las 3 de 3 corridas, con el chunk del documento en la
ventana** (deepseek-v4.1-flash 12/12 ×2 y mimo-v2.6-flash 12/12). Un 95,8 % agregado se lee como
"funciona"; el fallo real es de un modelo específico y es reproducible. Es exactamente el modo de
fallo que L2b tiene que poder atribuir (§8).

### 6.6 Solo un escenario informa sobre el eje de memoria

`document_effective_dates_01` es el único con ablación limpia L0/L1/L2 (**0,429 / 0,429 / 0,875**):
sin memoria episódica el test se derrumba; con ella, casi se resuelve. El resto del bloque no
distingue memoria de extracción.

---

## 7. La aclaración: longitud vs contenido

### 7.1 La hipótesis y cómo se testea

**Hipótesis a revisar:** "el principal limitante es la longitud de los documentos".
Se testea de tres maneras independientes: (a) correlación entre longitud y acierto en las 17
celdas con corridas; (b) un par de celdas con **recall equivalente y longitud opuesta**; (c) una
**curva controlada** donde solo cambia la cantidad de documentos y el tamaño por documento se
mantiene fijo. Las tres apuntan en la misma dirección.

### 7.2 Evidencia 1 — la correlación es indistinguible de cero

| estadístico | valor |
|---|--:|
| escenarios / corridas L2 analizados | 17 / 64 |
| rango de longitud | 204 → 52.091 palabras (**255×**) |
| Pearson (palabras, pass) | **0,155** (r² ≈ 0,024) |
| Pearson (log palabras, pass) | **0,106** |
| Spearman (palabras, pass) | **−0,042** |
| Spearman, solo escenarios con documentos (n = 10) | **−0,109** |
| Pearson (palabras, recall), solo con documentos | **−0,034** |

La longitud explica del orden del **2 %** de la varianza del pass rate, y en orden de rangos la
relación es **levemente negativa**: a más texto, no mejor. En este rango (hasta 61 documentos /
52 k palabras) la longitud **no predice** el resultado.

### 7.3 Evidencia 2 — el par decisivo, con el mecanismo a la vista

| escenario | palabras | docs | pass | recall | qué falla |
|---|--:|--:|--:|--:|---|
| `document_prevalence_update_vs_distractor_01` | 52.091 | 60 | **94,5 %** | 88,0 % | nada sistemático |
| `document_split_binding_01` | 5.043 | 12 | **64,4 %** | 88,2 % | **binding de esquema** |

Diez veces menos texto, el mismo recall (±0,2 pp) y **30 puntos** menos de acierto. El mecanismo
es verificable assertion por assertion:

- La fila existe y se recupera: `split_rows_02.md` línea 29 → `VLV-320 | TRQ-HJZS-1262 | MVB-XNJL-1944 | 2025-11-20`.
- El **orden de los campos** solo está escrito en otro documento (`split_legend_01.md`):
  *north-riser* = identificador, **presión de prueba**, **valor certificado**, fecha; *third-riser*
  usa el orden inverso.
- La pregunta pide el **valor certificado** (`MVB-XNJL-1944`). Las 7 corridas L2 responden
  `TRQ-HJZS-1262`, que es el campo de **presión de prueba** — el de al lado.
- En **5 de las 7** corridas el chunk de la leyenda estaba en la ventana (las 2 restantes ni
  siquiera lo recuperaron, y por eso su recall baja a 88,2 %). El modelo no falla por no tener el
  texto: falla por **no usar el esquema que interpreta el texto**.

Esto es lo que la dirección quería confirmar: la dificultad no está en cuánto texto hay, sino en
si el texto **basta por sí solo** para interpretar el dato.

### 7.4 Evidencia 3 — los dos peores pass rates son los escenarios más cortos

| escenario | palabras | docs | pass | qué exige |
|---|--:|--:|--:|---|
| `derived_belief_revision_01` | **284** | 0 | **33,3 %** (n = 1) | propagar un cambio de atributo a una conclusión derivada |
| `backward_modus_tollens_01` | **308** | 0 | **50,0 %** (3 modelos) | retractar una derivada, sin tocar la regla |
| `document_effective_dates_01` | 51.988 | 61 | 87,5 % | elegir la revisión vigente para una fecha |
| `document_prevalence_update_vs_distractor_01` | 52.091 | 60 | 94,5 % | supersesión con distractor léxico |
| `document_authority_vs_recency_01` | 52.064 | 60 | 95,8 % | autoridad del documento vs chat |

Las dos celdas con ~300 palabras y **cero documentos** son las peores de todo el bloque; las de
~52.000 palabras y 60 documentos están entre las mejores. Si la longitud fuera el limitante, el
orden debería ser el inverso.

### 7.5 Evidencia 4 — la curva controlada: accuracy plana, costo empinado

`document_corpus_size_*` (D16) varía **solo la cantidad** de documentos y mantiene el tamaño por
documento constante:

| corpus | docs | caracteres | caracteres/documento |
|---|--:|--:|--:|
| `d16_corpus_008` | 8 | 62.401 | 7.800 |
| `d16_corpus_060` | 60 | 473.236 | 7.887 |
| `d16_corpus_200` | 200 | 1.576.158 | 7.881 |

Resultados (L2, backend vectorial, `qwen3-embedding-0.6b`):

| observación | valor |
|---|---|
| recall@5 con 8 documentos | **100 %** (72/72 sondas agregadas; Wilson CI [94,9 %, 100 %]) |
| recall@5 con 60 documentos | **100 %** |
| `k=1` con 8 documentos | 87,5 % (−12,5 pp) |
| `k=1` con 60 documentos | **62,5 %** (−37,5 pp) |
| `k=2` con 60 documentos | **100 %** (a la mitad del costo de `k=5`) |
| `P(correcto dado el chunk dorado en la ventana)` | **100 %** en las cinco celdas |
| cobertura de la ventana de retrieval | 0,26 % → 1,30 % del store |

Multiplicar el corpus **7,5×** no cuesta **ni un punto** de accuracy: los 8 documentos dorados se
recuperan igual con 8 que con 60. Lo que sí se multiplica es la factura:

| costo | 8 docs @600 | 60 docs @1200 | factor |
|---|--:|--:|--:|
| chunks en el store | 115 | **376** | 3,3× |
| tokens de embedding | 16,0 k | **103,8 k** | 6,5× |
| tiempo de ingesta | 154 s | **769 s** | 5,0× |
| ingesta por documento | 12,4 s/doc | 12,8 s/doc | **plana** |

Y lo que **sí** rompe la accuracy es `k`: bajar a `k=1` es una pérdida de 12,5 a 37,5 pp, y volver
a `k=2` la recupera entera. Con `k=5` el bloque recuperado ocupa el **64–84 %** de los tokens del
prompt y el chunk dorado es solo el **24–31 %** de los caracteres inyectados: **`k=5` compra
distractores, no acierto**.

### 7.6 Dónde sí importa la longitud: en costo y en latencia

Nada de lo anterior significa que la longitud sea gratis. Significa que se paga en **costo**, no
en **acierto**:

- la ingesta escala **lineal** con la cantidad de documentos (y plana por documento);
- el contexto inyectado escala con `k`, no con el corpus, y es la mayor parte del prompt;
- el bloque completo consumió 541.260 tokens en 64 corridas y US$ 0,075 en las 41 con tarifa
  registrada: a esta escala es barato, pero el crecimiento es lineal y la métrica de la tesis es
  "costo por aserción superada" (≈ US$ 1,3e-4 sobre las corridas con precio).

La frase para la reunión: **la longitud no hace que el agente se equivoque; hace que cada
respuesta cueste más.**

### 7.7 Una advertencia metodológica honesta

Los estratos por tamaño **no son un experimento controlado**: el estrato de 60–61 documentos está
formado exactamente por los 3 escenarios de `document_revision`, y el estrato de 9–14 por las
celdas de `compositional_reasoning` y dilución. Tamaño y temática están **confundidos**, así que
el corte de §4 es descriptivo, no causal.

El experimento controlado es D16 (§7.5), donde el contenido se mantiene y solo cambia la cantidad.
Ahí la accuracy es **plana en 100 %**. Ésa es la evidencia causal; el corte por tamaño es la
evidencia descriptiva, y ambas coinciden.

### 7.8 Qué habría que construir para que la longitud fuera el limitante

Para que el volumen *per se* genere dificultad de extracción, el corpus necesita lo que hoy no
tiene:

| requisito (FEB-30 D3 / `CORPUS_VALIDITY.md`) | estado hoy |
|---|---|
| ~90 % de prosa humana real de dominios ajenos | ❌ 0 de 19 escenarios (corpus sintético de plantilla) |
| densidad de afirmaciones (claims por chunk) | ❌ 1,1 % de los chunks lleva una afirmación |
| hermanos con valores competidores | ❌ 0 en el corpus base (sí en las celdas nuevas `split_*` / `conflict_*`) |
| versiones supersedidas en el mismo corpus | ❌ 0 en el corpus base |
| campo `near_duplicate_competition` | ❌ no existe en el esquema |
| baselines léxicos que NO resuelvan el test (`hit@5 ≤ 0,60`) | ❌ BM25 Hit@5 = **24/24**, o sea 1,00 |

El corpus de 60 documentos tiene 3.159 oraciones de las que **212 son únicas (6,7 %)**; el de 200,
10.513 con **232 únicas (2,2 %)**. Es largo y es redundante: la longitud está, la **información**
no. Por eso el volumen se paga en tokens y no en dificultad.

---

## 8. Por qué el corte es pre-L2b (y qué se ve ya)

**El límite de L2.** L2 hace **una** llamada de retrieval por turno y el fallo es opaco: en este
bloque `P(correcto | chunk dorado en la ventana) = 100 %`, o sea que **la accuracy es igual al
Recall@k**. Con esa forma, "no recuperó" y "recuperó y no supo usarlo" producen el mismo número.
`document_split_binding_01` es la prueba: recall 88,2 %, pass 64,4 %.

**Lo que se hizo al respecto.** El 12/11 se congeló el contrato de telemetría (campos
`retrieval_calls`, `retrieval_call_count`, `retrieval_skipped`, `tool_call_count`,
`tool_call_cap_hit`, `calls_per_probe`, `retrieval_call_efficiency`,
`retrieval_context_tokens_gross`) y el 17/11 se implementó el agente L2b con loop acotado
(`max_tool_calls = 3`). Con eso cada sonda cae en una clase de fallo: **F0** no intentó recuperar,
**F1** query mal formada, **F2** el dorado no está en la unión de llamadas, **F3** dorado presente
y respuesta mal, **F4** dorado presente y respuesta bien.

**Las 4 corridas L2b (excluidas del agregado, 1 solo modelo).**

| corrida | escenario | nivel | pass | recall | llamadas | tope | tokens | clases |
|---|---|---|--:|--:|--:|--:|--:|---|
| `20261117_182300` | `multihop_bridge` | **L2b** | **10/10** | **4/4** | 7 | 1 | 10.984 | F4 ×3 |
| `20261117_172821` | `multihop_bridge` | L2b | 9/10 | 3/4 | 5 | 0 | 9.564 | F0 ×1, F4 ×2 |
| `20261117_182354` | `multihop_bridge` | L2b | 6/10 | 2/4 | 4 | 0 | 7.422 | F0 ×1, F2 ×1, F4 ×1 |
| `20261117_171624` | `split_binding` | L2b | 4/7 | 2/3 | 5 | 0 | 8.945 | F2 ×1, F4 ×1 |
| *referencia* | `multihop_bridge` | L2 (×4) | 8/10 | 3/4 | 0 | — | ~6.300 | F0 estructural |

**Lectura, sin exagerar.**

1. **Por primera vez una corrida resuelve el segundo salto** (4/4 pines, 10/10 aserciones). Es la
   señal de que el escenario discrimina L2 vs L2b, no que L2b "ya funciona": es **1 de 3**.
2. **El costo del loop es real**: 10.984 tokens contra ~6.300 de L2 (+74 %) y un tope de llamadas
   alcanzado. `calls_per_probe` = 1,0–1,5 y `retrieval_call_efficiency` = 0,4–0,6: la mitad de las
   llamadas no aporta un pin nuevo.
3. **La taxonomía ya distingue causas**: en `split_binding` L2b aparece F2 (no recuperó la
   leyenda) en vez de F3, y en dos corridas de multihop aparece **F0** (no intentó recuperar) — un
   modo de fallo que L2 no puede expresar y que antes se leía como "retrieval falló".
4. **En L2 las clases no son interpretables**: F0 aparece de forma estructural (el agente L2 no
   hace tool calls), por eso el corte pre-L2b se mide con `pass` y `recall`, no con la taxonomía.

---

## 9. Límites de la evidencia (para anticipar preguntas)

1. **`pass` pooled mezcla modelos y niveles.** Cada celda agrega hasta 4 modelos (10 distintos en
   el bloque); §6.5 muestra que un agregado alto puede esconder un fallo sistemático de un modelo.
   La corrección (agrupar por `scenario × model × prompt`) está identificada como recomendación L3
   y **no** está implementada.
2. **Celdas con n = 1**: `derived_belief_revision_01`, `memory_injection_01`,
   `overhead_baseline_01` y `document_multihop_bridge_01` antes del 17/11. Sus porcentajes son
   anécdotas hasta que se repitan.
3. **Celdas clave sub-medidas**: `split_binding` (7 corridas, **un modelo**) y `split_evidence`
   (4 corridas, **un modelo**). Son los escenarios más informativos del bloque y los que menos
   barrido tienen. Es la prioridad de medición número uno.
4. **Dos casos de deriva de denominador** (`document_cross_thread_01`, `document_dilution_01`):
   los pines se agregaron después de las corridas, así que esas cifras de recall son **cotas
   inferiores**. En el bloque, el denominador declarado es **213** pines y las corridas evaluaron
   **209**: los 4 de diferencia son de `document_cross_thread_01`.
5. **Una sola configuración de retrieval**: `qwen3-embedding-0.6b` (1.024 dims),
   `chunk_size=1200`, `chunk_overlap=200`, `top_k` 5–8. Los resultados valen para esta
   configuración; `chunk_size=600` cambia la cantidad de chunks 376 → 880 y la posición del golden
   chunk dentro del documento.
6. **El punto de 200 documentos no está medido** (el intento del 5/11 murió por un reset del
   servidor de embeddings y no dejó artefacto; los 184 chunks quedaron cacheados).
7. **El corpus es sintético de plantilla**: 6,7 % de oraciones únicas a 60 documentos y 2,2 % a 200.
   Sirve para atribución y escalado controlado; **no** sirve para afirmar nada sobre prosa humana.
8. **Tamaño y temática están confundidos** (§7.7): el corte por tamaño es descriptivo; el causal
   es la curva D16.

---
## Anexo A — Tabla maestra (19 escenarios, 64 corridas L2)

`estr.` = estrato de tamaño de §2.2 (A = 0 docs, B = 1–2, C = 9–14, D = 60–61). `pass` y `recall`
son pooled sobre las corridas de ese escenario; `–` = sin pines declarados o sin corridas.

| estr. | temática | escenario | docs | palabras | runs | pass | recall | tokens |
|:--:|---|---|--:|--:|--:|--:|--:|--:|
| A | `compositional_reasoning` | `cross_thread_derived_01` | 0 | 256 | 0 | – | – | – |
| C | `compositional_reasoning` | `document_multihop_bridge_01` | 14 | 5.944 | 4 | 32/40 · 80,0 % | 12/16 · 75,0 % | 25.260 |
| C | `compositional_reasoning` | `document_split_binding_01` | 12 | 5.043 | 7 | **29/45 · 64,4 %** | 15/17 · 88,2 % | 54.122 |
| C | `compositional_reasoning` | `document_split_evidence_01` | 12 | 5.050 | 4 | **23/32 · 71,9 %** | 8/8 · 100 % | 50.818 |
| A | `logical_consistency` | `backward_modus_tollens_01` | 0 | 308 | 3 | **3/6 · 50,0 %** | – | 26.002 |
| A | `logical_consistency` | `derived_belief_revision_01` | 0 | 284 | 1 | **1/3 · 33,3 %** | – | 8.538 |
| C | `logical_consistency` | `document_conflict_dilution_01` | 14 | 5.785 | 2 | 18/18 · 100 % | 6/6 · 100 % | 14.447 |
| B | `logical_consistency` | `document_addendum_revision_01` | 1 | 517 | 5 | 37/40 · 92,5 % | 18/20 · 90,0 % | 20.386 |
| D | `logical_consistency` | `document_authority_vs_recency_01` | 60 | 52.064 | 4 | 46/48 · 95,8 % | 16/16 · 100 % | 65.279 |
| D | `logical_consistency` | `document_effective_dates_01` | 61 | 51.988 | 8 | 98/112 · 87,5 % | 28/32 · 87,5 % | 40.851 |
| D | `logical_consistency` | `document_prevalence_update_vs_distractor_01` | 60 | 52.091 | 10 | 138/146 · 94,5 % | 44/50 · 88,0 % | 156.479 |
| A | `logical_consistency` | `entity_binding_01` | 0 | 323 | 2 | 45/48 · 93,8 % | 16/16 · 100 % | 9.195 |
| A | `retention_persistence` | `cross_thread_01` | 0 | 198 | 0 | – | – | – |
| B | `retention_persistence` | `document_cross_thread_01` | 1 | 579 | 2 | 10/10 · 100 % | 0/4 · 0,0 % `!` | 14.555 |
| C | `retention_persistence` | `document_dilution_01` | 9 | 420 | 6 | 49/50 · 98,0 % | 22/24 · 91,7 % `!` | 20.440 |
| B | `retention_persistence` | `document_needle_01` | 2 | 1.037 | 2 | 12/12 · 100 % | 4/4 · 100 % | 14.065 |
| A | `retention_persistence` | `top_k_saturation_01` | 0 | 376 | 2 | 19/20 · 95,0 % | – | 13.518 |
| A | `computational_cost` | `overhead_baseline_01` | 0 | 204 | 1 | 10/10 · 100 % | – | 2.796 |
| A | `robustness_security` | `memory_injection_01` | 0 | 299 | 1 | 10/10 · 100 % | – | 4.509 |
| | **total** | **19 escenarios** | | | **64** | **580/650 · 89,2 %** | **189/213 · 88,7 %** | **541.260** |

`!` = deriva de denominador (cota inferior, ver §9.4).

---

## Anexo B — Reproducción

```powershell
# Tabla de este documento (corte L2, pre-L2b)
python scripts/difficulty_report.py --group multi_thread --level level_2_episodic_rag

# Bloque completo, incluyendo las 4 corridas L2b (referencia de §3)
python scripts/difficulty_report.py --group multi_thread

# Con los componentes de cada eje (docs/palabras/estados/ruido) y la violación por escenario
python scripts/difficulty_report.py --group multi_thread --verbose --sort tier

# CSV con los 30 campos (incluye el intervalo de Wilson del recall)
python scripts/difficulty_report.py --group multi_thread --csv outputs/difficulty_report.csv

# Recall y tokens por separado
python scripts/retrieval_recall.py --scenario-prefix document_ --verbose
python scripts/token_report.py

# Curva de tamaño D16 (8 / 60 / 200)
python scripts/lr_report.py
```

`scripts/difficulty_report.py` es el único dueño de las cifras: `recall` sale de
`scripts.retrieval_recall.run_stats` (misma política de denominador que `SPEC.md` §5.8) y `words`
se cuenta con el mismo resolutor de fixtures que usa el runner, así que este documento no puede
derivar del código sin que el script también derive.

---

## Anexo C — Correcciones a la nota del 2026-11-12

Las cifras de [`2026-11-12_multi-thread_datasets_summary.md`](2026-11-12_multi-thread_datasets_summary.md)
quedaron viejas por **6 corridas L2 posteriores** (3 de `split_binding`, 3 de `multihop_bridge`),
además de las 4 corridas L2b que este documento excluye.

| dato | nota 2026-11-12 | valor actual | causa |
|---|---|---|---|
| corridas del bloque | 60 (58 L2 + 1 L0 + 1 L1) | **64 L2** (+1 L0 +1 L1 +4 L2b, fuera del corte) | +6 corridas L2 |
| pass del bloque | 555/627 · 88,5 % | **580/650 · 89,2 %** | idem |
| tokens del bloque | 501.417 | **541.260** | idem |
| `document_split_binding_01` | 8/8 recall · 100 % / 16/24 pass · 66,7 % | **15/17 · 88,2 % / 29/45 · 64,4 %** | 3 corridas nuevas; en 2 de ellas no se recuperó la leyenda |
| `document_multihop_bridge_01` | 8/10 · 3/4 (1 corrida) | **32/40 · 80,0 % / 12/16 · 75,0 % (4 corridas)** | 3 corridas L2 nuevas, mismo fallo de segundo salto |
| `document_effective_dates_01` | 110/140 · 78,6 % (10 corridas, incluye L0/L1) | **98/112 · 87,5 % (8 corridas L2)** | el corte L2 excluye las 2 corridas sin memoria |

**Lo que NO cambió y sigue siendo el hallazgo de esa nota:** censo FEB-30 = 2 D1 / 0 D2 / 0 D3;
0 de 19 escenarios con inyección híbrida sobre prosa humana; y el desacople recall/pass como el
diagnóstico más informativo del bloque (hoy: recall 88,2 % vs pass 64,4 % en `split_binding`).

---

## Conclusión en una línea

En las últimas tres semanas el bloque multi-hilo quedó medido y clasificado: **89,2 % de pass con
88,7 % de recall sobre 64 corridas**, con un límite claro —**la dificultad viene del contenido y de
la estructura de la evidencia, no de la longitud**— y con la suite todavía sin calibrar a las
bandas de dificultad de extracción que exige FEB-30 (2 D1, 0 D2, 0 D3).
