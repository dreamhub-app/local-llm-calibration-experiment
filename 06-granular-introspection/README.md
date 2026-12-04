# Point 1 — granular introspection for a single reasoning step

Builds on point 0 (`../05-memory/`): no longer a single confidence value for
the whole answer, but a signal for each step of a multi-stage reasoning
chain — to be able to localize *which* step is weak, a prerequisite for
roadmap point 2 (a control loop that only acts on the uncertain step).

## Structure

- `genera_benchmark.py` → `benchmark_passi.json`: 60 problems with **exactly
  2 fixed steps** (30 Math: two-stage purchases/speed/discounts; 30 Logic:
  chains of 2 modus-ponens deductions or weekday arithmetic). Ground truth
  for BOTH steps is computed in Python inside the generator itself (never
  hand-typed), so it's guaranteed correct by construction.
  Note: only 5 underlying templates generate the 60 questions (surface
  variety via random names/numbers, not 60 conceptually distinct problems)
  — enough for a first pass, to widen if it saturates.
- `run_introspezione.py`: for each question, reusing the start/stop
  infrastructure from `../00-data-collection/run_calibrazione.py`, collects:
  1. **global**: a declared confidence for the whole problem (the usual
     protocol, for comparison).
  2. **granular declared**: a JSON with a result+confidence for each of the
     2 steps (temperature 0).
  3. **granular self-consistency**: the same 2-step JSON requested 5 times
     at temperature 0.8; for each step, the fraction of samples agreeing on
     that single result.
- `analizza_passi.py`: Brier score and a localization test (when exactly
  one of the two steps is wrong, is the signal on that step more "at risk"
  than the signal on the correct step?) for each of the three signals.

## Result (2026-12-01, Qwen3.5-4B, 60 questions)

First pass (declared confidence only, global+granular): **negative but
informative**. Qwen3.5-4B always declares 100% confidence, both globally
and per step — zero variance across all 60 questions. The observed Brier
improvement going from global to granular (0.333 → 0.150) wasn't
calibration: with constant confidence, Brier = 1 − accuracy by construction.
The real effect was that **forcing an explicit 2-step format raises
accuracy** (66.7% → 91.7%/78.3%), a "chain-of-thought via structured
output" effect known in the literature, but different from what was being
looked for. Also checked on `00-data-collection/`'s CSVs: LFM3 and
Qwen3.5-9B too almost always declare 100% — declared confidence is a weak
signal even at step granularity, consistent with `01-post-hoc/`.

Second pass (added per-step self-consistency): **it works**.

| Signal | Brier score (averaged over 2 steps) | Localization (8 cases with exactly one wrong step) |
|---|---|---|
| Global (single confidence) | 0.333 | n/a |
| Granular, declared confidence | 0.150 | 0/8 (0%) |
| **Granular, self-consistency** | **0.102** | **7/8 (88%)** |

Per-step self-consistency correctly localizes the weak step in 7 out of 8
cases. The one missed case (p40) is a "confident and systematic" error: the
model gets it wrong the same way in all 5 samples (agreement 1.0 even on
the wrong step) — the known limit of self-consistency (it can't tell a
deterministic error apart from a correct answer), already described in
`01-post-hoc/`.

## Extended to LFM3 and Qwen3.5-9B (2026-12-01): localization quality depends on the model

Same benchmark, same protocol, across the three available models:

| Model | Global accuracy → final-step accuracy | Granular Brier (confidence / self-consistency) | Self-consistency localization |
|---|---|---|---|
| LFM3-1.7B | 21.7% → 37.9% | 0.499 / 0.248 | 14/24 = 58% (barely above chance) |
| Qwen3.5-9B | 76.7% → 96.7% | 0.017 / 0.026 | 2/2 = 100% (n too small to trust) |
| Qwen3.5-4B | 66.7% → 78.3% | 0.150 / 0.102 | 7/8 = 88% (the most informative) |

Two confirmations and one discovery:
- **The "2-step format raises real accuracy" effect is robust** across all
  three models, not an isolated case on Qwen3.5-4B.
- **Per-step declared confidence stays useless everywhere** (almost always
  100%, confirmed on LFM3 and Qwen3.5-9B too — the same limit already known
  at the whole-answer level).
- **Localization quality via self-consistency depends on the model's
  capability on this specific task**, not just on the signal existing: on
  LFM3 (very weak here, 38% final-step accuracy) self-consistency is barely
  more informative than chance; on Qwen3.5-9B there are too few real errors
  to say anything (n=2, not a robust result even though 100% looks great);
  Qwen3.5-4B turned out to be the right weak spot — capable enough to have
  a meaningful self-consistency signal, fallible enough to have a sample of
  errors to measure it on. For this kind of experiment, it matters to pick
  a model in the "mid capability zone" for the task, not the strongest or
  weakest one available.

Note on Qwen3.5-9B's low Brier: this is not proof of good calibration, it's
the same statistical artifact seen before (when accuracy is very close to
100% and the signal is nearly constant at the maximum, Brier is low by
construction, not because the signal discriminates anything). The metric
that matters for this experiment is localization, not Brier alone.

## Known limits / next steps

- The benchmark is small (60 questions, 5 templates) and fixed at 2 steps —
  not tested on longer or more heterogeneous chains.
- Not yet tested with DeepSeek-R1-Distill-Qwen-7B (the downloaded model
  meant for "genuine" chain-of-thought reasoning instead of JSON-forced) —
  needs a pipeline adaptation (no system prompt, temperature 0.5-0.7, see
  project memory).
- Next roadmap step: point 2, a control loop that uses this signal to
  *act* (e.g. redo only the low-agreement step instead of the whole
  chain) — only makes sense now that the localization signal is shown
  reliable, and only on models in the "mid capability zone" where there's
  a real sample of errors to work with.
