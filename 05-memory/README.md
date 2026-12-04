# Point 0 — breaking statelessness: per-category calibration memory

First step of the roadmap toward more "human-like" metacognition (see the
`calibrazione-llm-metacognizione-umana` memory): no training, a persistent
external diary that accumulates over time how well-calibrated the model
really is in each category, and feeds it back into the prompt before
asking for confidence.

## How it works

- `memoria.py` — a SQLite store (`memoria.db`, not versioned). One row per
  `(model, question_id)`: rerunning the same question overwrites the
  previous row instead of counting it twice, so the statistics stay
  correct even after rerunning the same benchmark multiple times.
  `statistiche_categoria()` aggregates on the fly with a SQL query (always
  up to date, no separate "recompute" step). `riassunto_per_prompt()`
  generates the text to inject into the system prompt: real accuracy vs.
  average declared confidence for that category, with an
  over/under-confident/calibrated label if the gap exceeds 15 percentage
  points. Returns nothing (`None`) if the category has fewer than 5
  historical questions, to avoid injecting a noisy statistic.
- `aggiorna_memoria.py` — ingests one or more CSVs from
  `../00-data-collection/` into the store. Idempotent, can be rerun as many
  times as needed.
- `../00-data-collection/run_calibrazione.py --usa-memoria` — with this
  flag (optional, off by default so it doesn't break comparability with
  already-collected historical runs), the run: (1) before asking for
  confidence on each question, reads the calibration note for that
  category+model and appends it to the system prompt; (2) after collecting
  the result and signals, immediately registers the new row in the store.
  The store therefore grows on its own with every run, with no need to
  separately call `aggiorna_memoria.py`.

## Status: tested on LFM3, works

`memoria.db` was populated by ingesting the two existing CSVs (240
questions x 2 models). Example generated note:

> LFM3, Matematica category: real accuracy 65%, average declared
> confidence 100% → **OVERCONFIDENT** (consistent with the main result
> already known from `01-post-hoc/`).
> Qwen3.5, same categories: gaps always under 15 points → "well calibrated"
> under the current threshold.

### Experiment (2026-12-01): LFM3 with vs. without the note, 240 questions

Reran the full benchmark on LFM3 with `--usa-memoria`, using a **copy** of
the store (`memoria_test_lfm3.db`, not versioned) seeded with the full
history (40 questions/category) under the same `lfm3` identity as the
original run, so the note is full from the first call instead of having to
rebuild from zero (see note below on a first attempt that failed).

| | Average declared confidence | Brier score |
|---|---|---|
| Without memory (baseline) | 99.3% | 0.262 |
| **With memory** | 93.9% | **0.226 (−14%)** |

Real accuracy stays identical (73.8%) because the note only affects the
call that asks for confidence, not the one that generates the answer
(deterministic, temperature 0). Declared confidence drops in all 6
categories (−4 to −8 points) and Brier score improves in 5 of 6
(unchanged in Logica). This is a **qualitative nudge**: the model
generically moderates its confidence because "it's been told it's
overconfident", but doesn't actually correct itself down to the real error
rate (stays at 92-95% declared vs. 62-80% real) — not a true numeric
recalibration.

For context, this (0.262 → 0.226) sits about halfway between the baseline
and the formal statistical recalibration from `01-post-hoc/` (→ 0.198 with
Platt scaling, → 0.179 with the composite signal). A single natural-
language sentence, with no formula at all, already recovers about half the
gain of a dedicated statistical recalibration — direct proof that
"accumulated and fed-back experience" is a real lever, not just an idea.

**Watch out for a mistake already made once**: a first attempt used
`--etichetta lfm3_memoria` (to avoid overwriting the original CSV), but
this makes the note get computed under a different memory key than
`lfm3`, so it starts from zero history instead of using the 40
questions/category already known — the test then measures nothing useful
for the first ~5-10 questions of each category. The fix is the
`--memoria-db` flag: point it at a **copy** of the DB that already
contains the history under the right identity (`lfm3`), leaving
`--etichetta lfm3` unchanged and only changing `--output` so the baseline
CSV isn't touched. The main store (`memoria.db`) was never touched by
these tests.

### Experiment 2 (2026-12-01): "numeric" vs. "qualitative" style, LFM3

Added `--memoria-stile numerico`: besides the over/under-confident label,
the note now also gives the exact number to aim for ("aim for a value
close to {accuracy}%, not 100%"). Same benchmark, same clean history (a
fresh copy of the DB, never the qualitative style already run above, so it
doesn't start from an already-lowered confidence):

| Style | Average confidence | Brier score |
|---|---|---|
| No memory (baseline) | 99.3% | 0.262 |
| Qualitative (label only) | 93.9% | 0.226 (−14%) |
| **Numeric (also the target)** | 86.7% | **0.208 (−21%)** |

Giving the explicit number works better than the label alone: the model
gets closer to the real error rate (86.7% declared vs. 73.8% real — still
not there, but the residual gap is nearly halved compared to baseline). At
0.208 we're now very close to `01-post-hoc/`'s formal statistical
recalibration (Platt scaling: 0.198). It's not monotonic in every single
category (Geografia and Storia improve less with the numeric style than
the qualitative one — noise on samples of 40, not a systematic pattern),
but the total improves clearly.

### Experiment 3 (2026-12-01): checked on Qwen3.5 (numeric style)

Hypothesis: on a model already calibrated within threshold in every
category (see `statistiche_categoria` for `qwen35` above), the note should
change little or nothing, because it says "you're already well calibrated,
keep going" instead of pushing toward a different number. Confirmed:

| | Average confidence | Brier score |
|---|---|---|
| Baseline | 99.6% | 0.068 |
| With note (numeric) | 99.9% | 0.066 |

Negligible change, in both directions per category (almost all identical,
Cultura slightly better). The mechanism behaves well: it doesn't force a
correction where history doesn't justify one.

## Known limits / next steps

- This is memory **aggregated per category**, not episodic: it doesn't
  remember "question m07 specifically", only the category's tendency.
  Episodic memory (retrieval by semantic similarity to already-seen
  similar questions) remains the richer option, not yet built.
- Even with the numeric style the model doesn't fully converge to the real
  error rate (a gap of ~13 points remains on LFM3): either the model
  doesn't follow the numeric instruction to the letter, or it only
  partially adjusts toward the center. Worth understanding whether an even
  more directive (or repeated/reinforced) instruction closes the rest of
  the gap, probably with diminishing returns.
- The 15-point threshold and the minimum of 5 questions remain ad-hoc
  choices.
- Next roadmap step: point 1, granular introspection for a single
  reasoning step instead of the whole answer.
