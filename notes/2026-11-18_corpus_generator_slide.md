# Generador de corpus sintético — material para diapositiva

> **Fecha:** 2026-11-18 · **Fuente:** `scripts/generate_corpus.py` (stdlib only),
> `datasets/documents/README.md`, `scripts/build_d16_scenarios.py`.
> **Para:** una diapositiva del capítulo de metodología. Las tres variantes de §7 están escritas
> para copiar y pegar según el espacio disponible.
> **Precisión:** cada afirmación se verifica contra el código; las constantes (10 temas, 8 secciones,
> 16 oraciones, 3–5 por sección, sección 2, `1 + k·docs//count`, regex de respuesta, 4 guardas,
> exit code 2) son las del script, no estimaciones.

---

## 1. Titular de la diapositiva

**El volumen de contexto es un parámetro, no texto escrito a mano.**
`scripts/generate_corpus.py` genera el corpus desde una semilla; cualquiera regenera archivos
**byte-idénticos** con la misma semilla. Escribir a mano 60 documentos de 8.000 caracteres no es
ni revisable ni reproducible.

---

## 2. Diagrama (5 cajas)

```
  --seed 7 ──┐
  --docs N ──┤        ┌───────────────────────────────────┐
  --chars ───┴───────▶│ 1 · ESQUELETO                     │
                      │    título (pool de 10 temas) +    │
                      │    8 secciones + Facility/Row     │
                      └────────────────┬──────────────────┘
                                       ▼
                      ┌───────────────────────────────────┐
                      │ 2 · CUERPO                        │
                      │    3–5 oraciones por sección, de  │
                      │    un pool de 16 plantillas, +    │
                      │    referencia única, hasta        │
                      │    --chars-per-doc                │
                      └────────────────┬──────────────────┘
                                       ▼
                      ┌───────────────────────────────────┐
                      │ 3 · AGUJA                         │
                      │    1 oración opaca en la sección  │
                      │    2 de N documentos, elegidos    │
                      │    por espaciado uniforme         │
                      │    (1 + k·docs//count)            │
                      └────────────────┬──────────────────┘
                                       ▼
                      ┌───────────────────────────────────┐
                      │ 4 · GUARDAS                       │
                      │    formato · respuesta ×1 ·       │
                      │    entidad ×1 · sonda sin eco     │
                      │    → aborta con exit code 2       │
                      └────────────────┬──────────────────┘
                                       ▼
                      ┌───────────────────────────────────┐
                      │ 5 · SALIDA                        │
                      │    corpus_000.md … corpus_00N.md  │
                      │    + corpus_manifest.json         │
                      │      (seed, agujas, sha256)       │
                      └───────────────────────────────────┘
```

---

## 3. Cómo se arma cada documento

| Paso | Qué hace el script | Constante del código |
|---|---|---|
| Esqueleto | Título `# Corpus Note 003: <tema>`, línea `Facility / Row / Service port`, `Classification: Internal. Owner: Platform Operations.` | 10 temas · 4 facilities · 8 rows · 8 port blocks |
| Secciones | Encabezados `## <n>. <título>`; los 8 títulos se reciclan si el documento es más largo | Scope, Responsibilities, Procedure, Verification, Rollback, Escalation, Records, Review cadence |
| Cuerpo | 3–5 oraciones por sección, elegidas del pool, cada una con sufijo único (`Reference CORPUS-003-02.`) para que el documento no sea un duplicado literal | 16 oraciones plantilla |
| Corte | Se agregan párrafos hasta alcanzar `--chars-per-doc` (mínimo aceptado: 200) | default 4.000 |
| Aguja | La oración se planta al final de la sección indicada; si el documento no llega, va al final | `--needle-section` (default 2) |

**La aguja** es un par `(entidad, respuesta)` **opaco**: ambos lados son tokens aleatorios sin
relación semántica con el tema.

```
oración:  The calibration code for the cooling loop LOOP-412 is ARC-9F3K-2214.
sonda:    What is the calibration code for the cooling loop LOOP-412?
```

La sonda **nombra la entidad y nunca la respuesta**: el chunk dorado es necesario para acertar.

---

## 4. La propiedad que hace válido el test: no-inferibilidad

El generador **verifica y aborta (exit code 2)** si alguna guarda falla:

| # | Guarda | Condición que exige |
|---|---|---|
| 1 | Formato | la respuesta matchea `^[A-Z]{3}-[A-Z0-9]{4}-[0-9]{4}$` |
| 2 | Respuesta única | aparece **exactamente 1 vez** en todo el corpus |
| 3 | Entidad única | aparece **exactamente 1 vez** en todo el corpus |
| 4 | Sonda limpia | la sonda no contiene su propia respuesta |

**Consecuencia:** la respuesta no se puede adivinar, ni inferir del prompt, ni reconstruir desde un
documento hermano. Sin el chunk dorado la pregunta es **imposible**, que es lo que permite leer
`Recall@k` como una medida y no como una coincidencia.

---
## 5. Reproducibilidad y trazabilidad

- **RNG dedicado para las agujas**: `random.Random(f"{seed}:needles:{docs}")`, separado del RNG de
  los cuerpos (`random.Random(seed)`). Así los cuerpos no cambian al activar agujas, y
  `corpus_000…N` quedan **byte-idénticos** entre los corpus de 8, 60 y 200 documentos: la única
  variable que cambia es la **cantidad**.
- **Cada corpus tiene su propio set `(entidad, respuesta)`** (la semilla incluye el tamaño), así que
  una sonda solo es válida dentro de su corpus.
- **`corpus_manifest.json`**: `seed`, `prefix`, `docs`, `chars_per_doc`, la lista `needles`
  (`doc_id`, `entity`, `answer`, `probe`, `sentence`, `section`) y, por archivo, `doc_id`, `file`,
  `chars`, `sha256`, `has_needle`.
- **100 % offline y sin dependencias** (stdlib); `--dry-run` informa sin tocar el filesystem.

---

## 6. Comandos y parámetros

```bash
# Curva D16: mismo seed, mismo tamaño por documento, distinta cantidad
python scripts/generate_corpus.py --docs 8   --chars-per-doc 6000 --seed 7 \
    --needles 8 --out datasets/documents/d16_corpus_008
python scripts/generate_corpus.py --docs 60  --chars-per-doc 6000 --seed 7 \
    --needles 8 --out datasets/documents/d16_corpus_060

python scripts/build_d16_scenarios.py     # emite los tres YAML de escenario
```

| Flag | Para qué |
|---|---|
| `--docs N` | cantidad de documentos |
| `--chars-per-doc N` | longitud objetivo por documento (≥ 200) |
| `--seed N` | determinismo (default 7) |
| `--needles N` | planta N pares opacos `(entidad, respuesta)`, uno por documento |
| `--needle-section N` | sección que lleva la aguja (default 2) |
| `--needle-doc N` | documento que lleva la aguja (modo de una sola aguja) |
| `--needle ''` | desactiva la aguja |
| `--prefix`, `--out` | nombres y directorio de salida |
| `--dry-run` | reporta sin escribir |

---

## 7. Las tres versiones para la diapositiva

### 7.1 Siete bullets (diapositiva estándar)

- **El corpus se genera, no se escribe**: `--seed`, `--docs`, `--chars-per-doc` → archivos
  byte-idénticos.
- **Documentos homogéneos a propósito**: 10 temas × 8 secciones × 16 oraciones plantilla, con una
  referencia única por oración.
- **Aguja opaca**: una oración `(entidad → respuesta)` en la sección 2 de N documentos, elegidos por
  espaciado uniforme.
- **La sonda nombra la entidad, nunca la respuesta**: sin el chunk dorado la pregunta es imposible.
- **Cuatro guardas con aborto**: formato, respuesta ×1, entidad ×1, sonda sin eco.
- **Manifest con sha256**: seed, agujas y hashes por archivo → auditable y regenerable.
- **Límite honesto**: texto de plantilla (6,7 % de oraciones únicas a 60 documentos) → mide retrieval
  y atribución, no dificultad de lectura.

### 7.2 Tres bullets (poco espacio)

- **Generado desde una semilla**: esqueleto fijo + pool de oraciones ⇒ el volumen es un parámetro y
  todo se regenera byte a byte (manifest con `sha256`).
- **Aguja no-inferible**: una oración `(entidad → respuesta)` en N documentos; el generador aborta si
  la respuesta o la entidad se repiten, si el formato no cierra o si la sonda filtra la respuesta.
- **Trade-off explícito**: documentos léxicamente parecidos (presión de dilución real), pero prosa de
  plantilla ⇒ mide retrieval, no dificultad de extracción.

### 7.3 Guion de 20 segundos

> "El corpus se genera desde una semilla con un esqueleto fijo y un pool de oraciones, así que el
> volumen es un parámetro y todo es reproducible byte a byte. En documentos elegidos por espaciado
> uniforme se planta una aguja única —entidad y respuesta opacas— y el generador aborta si la
> respuesta se repite, si la entidad se repite o si la sonda filtra la respuesta. Eso garantiza que
> sin el chunk dorado la pregunta sea imposible. La contracara: es texto de plantilla, mide
> retrieval, no dificultad de lectura."

---

## 8. Si preguntan "¿por qué no textos reales?"

Porque el generador compra tres cosas que la prosa real no da: **control de la cantidad** (8/60/200
con los primeros N documentos idénticos), **atribución** (una única oración lleva la respuesta, así
que un acierto es evidencia y no suerte) y **regenerabilidad** (sha256 por archivo). Lo que no
compra es dificultad de extracción: eso exige prosa humana ajena, densidad de afirmaciones y valores
competidores — los requisitos D3 que hoy el corpus no cumple (ver
[`2026-11-18_three_week_summary_directors.md`](2026-11-18_three_week_summary_directors.md) §7.8).

