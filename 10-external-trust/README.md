# Point 4, a second path — an EXTERNAL trust score, zero introspection

`09-meta-meta/` tried four times to ask the model "how much do you trust
your own judgment" in natural language — and broke in four different ways
(no discrimination, mechanical copying of a number, a partial or inverted
signal, noise with no anchor). The hypothesis here is different: **don't
ask the model anything**. Compute the trust score from an external
orchestrator, using only signals already measured elsewhere in the
project — no new model calls for the first validation.

## Two distinct quantities

- **`confidenza_esterna(q)`** (external confidence) — an external
  reconstruction of "how much to trust that this answer is correct", from
  (a) the category's historical accuracy (the idea from `05-memory/`, here
  recomputed **leave-one-out** from the `00-data-collection/` CSVs so it's
  never validated on the same data used to build the estimate) and (b) the
  resampling agreement margin (already in those CSVs, `self_consistency`
  column — how CLEAR the majority is, not just what it is, the idea from
  `07-control-loop/`). It plays the same role as the model's declared
  confidence: it's evaluated with the same Brier score, directly
  comparable to the already-known numbers.
- **`trust_score(q)`** — how much the model's DECLARED confidence agrees
  with the external reconstruction (`100 - |declared - external|`).
  Answers point 4's original question without ever interrogating the
  model.

A third signal the formula anticipates (`trust_score.py`, function
`applica_flag_verifica`) — the inconsistency flag from `08-external-
feedback/`'s external verification — is always `None` here: those
benchmarks don't share question IDs with `00-data-collection/`. Integrating
it requires aligning the IDs, left as a future extension.

## Validation methodology

`gamma` (the formula's only free parameter) is fit **only on LFM3 data**
with a small grid search minimizing `confidenza_esterna`'s leave-one-out
Brier score, then **frozen and applied unchanged** to Qwen3.5-9B — a
genuine out-of-sample test, not a re-validation on the same data the
formula was fit on, as required. No new model calls: everything computed
from the CSVs already collected in `00-data-collection/`.

## Results (`python3 valida_trust_score.py`)

Gamma fit on LFM3: **0.3** (fitting Brier 0.191).

| Model | Declared Brier | `confidenza_esterna` Brier | Ref. composite (`01-post-hoc/`) |
|---|---|---|---|
| LFM3-1.7B (fitting) | 0.262 | **0.191** (−27%) | 0.179 |
| Qwen3.5-9B (out-of-sample) | 0.068 | **0.051** (−25%) | 0.041 |

**This is the solid result**: an estimate built WITHOUT ever reading the
model's declared confidence (only category history + resampling margin)
beats declared confidence on both models, with `gamma` fit on one model
only and applied unchanged to the other — and it does so while getting
quite close to `01-post-hoc/`'s composite signal, which instead USES
declared confidence (plus entropy) as input and is fit with 5-fold
cross-validation on the same data it evaluates. The comparison isn't
perfectly even (the composite has more information and a more
sophisticated fit), but the residual gap (0.191 vs. 0.179; 0.051 vs. 0.041)
is small.

| Model | Pearson(trust_score, real per-question error) | Spearman |
|---|---|---|
| LFM3-1.7B | −0.17 | −0.10 |
| Qwen3.5-9B | **−0.49** | −0.24 |

A real but modest signal on LFM3, cleaner on Qwen3.5-9B — unlike
`09-meta-meta/` (where the strongest, if partial, signal was on LFM3 and
the one on Qwen3.5-9B was inverted), here it's the more capable model that
gives the cleaner per-question discrimination.

## An honest warning, not to be hidden

The category-level correlation is almost perfect — **Pearson(mean trust
per category, real gap) = −1.00 on LFM3, −0.98 on Qwen3.5-9B** — a number
that, in isolation, would look like a stunning validation (and would, in
one stroke, resolve the sign inversion seen in `09-meta-meta/`'s forced
choice, where LFM3 gave −0.76 and Qwen3.5-9B +0.75). **Don't trust it
without context**: declared confidence, on both models, is nearly flat per
category (roughly 98.9-100% — checked again here, the same phenomenon
already known from chapter 2 of the report). When declared confidence is
nearly constant, `confidenza_esterna(q)` almost coincides with just the
category's historical accuracy, and `trust_score` algebraically reduces to
something very close to `100 − real_gap` — a correlation near −1 is then
largely an arithmetic consequence of an already-known fact, not an
independent discovery. The honest comparison on this point remains the
Brier score above and the per-question correlation (weaker, but genuinely
outside this problem, because there declared confidence isn't perfectly
constant question by question).

## Per-category disaggregation (same day)

The per-question Pearson aggregated across all 6 categories together
(−0.17 LFM3, −0.49 Qwen3.5-9B) could hide categories where the signal is
strong and others where it's absent. Recomputed SEPARATELY within each
category:

| Category | LFM3 Pearson | Qwen3.5-9B Pearson | Qwen3.5-9B % correct |
|---|---|---|---|
| Cultura | +0.10 | −0.52 | 92.5% |
| Geografia | −0.23 | −0.17 | 97.5% |
| Logica | +0.21 | −0.30 | 87.5% |
| Matematica | −0.07 | **−0.75** | 87.5% |
| Scienza | −0.19 | −0.80 | 95.0% |
| Storia | −0.19 | −0.43 | 100.0% |

**On LFM3**: weak and inconsistent in every single category (no stable
sign) — not an average hiding a strong subset, it's weak everywhere.
Confirms the aggregate result, doesn't change it.

**On Qwen3.5-9B**: here disaggregation changes the picture. Inspecting
**Storia** (100% correct) row by row: 39 of 40 questions are identical
(correct, declared confidence 100, real error 0) — all the "signal" behind
that −0.43 comes from a SINGLE off-pattern point (`s22`). A correlation
dominated by a single outlier isn't a reliable result, regardless of sign.
The same holds, to a lesser extent, for Geografia/Scienza/Cultura (all
≥92.5% correct: very few errors, so very little real variance to
correlate). **Where there are real errors to diagnose instead**
(Matematica and Logica, 87.5% correct) the signal is genuine and well
behaved: inspecting Matematica row by row, the 5 wrong answers all have a
lower resampling margin (0.20-0.60) than the correct answers (almost all
1.00), and the trust score correctly reflects it (68-81 on the wrong ones
vs. 90 on the correct ones) — the −0.75 Pearson here is a real result, not
an artifact.

**Lesson, consistent with the rest of the project**: the mechanism works
when there are real errors to calibrate against — the same "mid capability
zone" already seen in `06-granular-introspection/` (a model too good at a
task doesn't leave enough variance to validate anything, regardless of how
good the method is).

**Bug found along the way, worth flagging**: the `spearman()` function
reused from `analizza_meta_meta.py` doesn't handle ties (tied ranks) —
with many identical rows (common when accuracy is high) it assigns
arbitrary ranks instead of averaging them across ties, producing
unreliable values exactly in the degenerate cases above (e.g. Storia:
Spearman +0.75 despite 39/40 identical rows). Not fixed here, to avoid
altering comparability with numbers already published in the report; worth
keeping in mind if `spearman()` is reused on data with many ties.

## Operational version: wired to `05-memory/`'s live DB (same day)

Everything above uses a static leave-one-out over already-collected CSVs,
useful only to validate the formula. `trust_live.py` is the version meant
for real use: it reads history directly from `memoria.db` (the same
database `05-memory/` updates every time a new response comes in), via a
new `statistiche_estese()` function (like `memoria.py`'s
`statistiche_categoria()`, but also includes the mean of
`self_consistency`, needed here but not returned by that one). Same
caution threshold used elsewhere in the project: if the category has fewer
than 5 historical questions, it returns `None` instead of inventing a noisy
statistic.

**A genuine end-to-end test** (`demo_domanda_nuova.py`, not a simulation):
a brand-new question never seen before ("what is 34 times 28?"), asked to
LFM3 actually running on `llama-server`. The model declares 100%
confidence (the usual pattern), but 5-sample resampling shows very low
agreement (margin 0.2 — the model also explores the wrong path, 2772,
before converging on 952 in the final, correct, answer). Combining this
with LFM3/Matematica's live history (65% accuracy, historical mean margin
0.525), `confidenza_esterna` drops to **55.2** and `trust_score` flags that
the declared confidence (100) is NOT well supported (55.2) — a correct
warning in substance (resampling really does show strong uncertainty) even
though in this specific case the final answer turned out right: the trust
score measures how JUSTIFIED the declared confidence is by the evidence,
not whether the answer is correct. The response was then registered in
`memoria.db` (`n` for LFM3/Matematica: 40→41), closing the full operational
loop (question → answer → trust score → history update for the next
question).

## How to rerun

```bash
cd 10-external-trust
python3 valida_trust_score.py       # no model calls, reads the 00-data-collection/ CSVs
python3 trust_live.py               # no model calls, reads 05-memory/'s live DB
python3 demo_domanda_nuova.py       # a real model call (starts/stops llama-server on its own)
```

## Convergence over time (20 new sequential questions, same day)

`sequenza_convergenza.py` runs 20 new Matematica questions (never seen by
LFM3, `benchmark_sequenza.json`) one after another on the same server,
registering each response in `memoria.db` IMMEDIATELY after evaluating it,
so the next question sees already-updated history — genuine sequential
use, not 20 independent calls. `analizza_convergenza.py` (no new model
calls) looks at whether the historical-accuracy estimate settles down or
keeps drifting freely:

- The historical estimate (accuracy for `lfm3/Matematica`) stayed within a
  **5.6-point** range (61.8%-67.4%) across all 20 new questions, while n
  grew from 41 to 60.
- For comparison, the EXPECTED binomial standard error at n=41 (p≈0.66) is
  ±7.4 points, at n=61 it's ±6.1 points — the observed range sits inside
  the noise band expected at this n, nothing suggesting systematic drift
  (but 20 questions are too few to rigorously prove asymptotic convergence,
  only to rule out clearly unstable behavior).
- Accuracy computed on ONLY the 20 new questions (independent of prior
  history) ends at 60.0%, vs. the pre-sequence historical estimate of
  65.9% — within less than one standard deviation, consistent.

**Honest read**: no spectacular proof of convergence (the sample is too
small), but no sign of instability or drift either: the mechanism behaves
sensibly.

## A real intervention: abstaining when the trust score is low (same day)

First idea, tried and DISCARDED by a consistency check: overwrite the
answer with the resampling majority when trust score is low (the same
mechanism as `07-control-loop/`, triggered by the trust score instead of a
per-step risk flag). Result: **0 cases out of 20** satisfy "low trust" AND
"a true majority available to act on" at the same time — all 6
low-trust questions have a resampling margin of 0.2 (no majority). This
isn't a coincidence: `margin` feeds both the trust-score formula and the
"true majority" rule required to act, so the two events are nearly
mutually exclusive by construction. A structural limit discovered
empirically, not hidden.

**Action chosen instead**: abstain (flag "needs review" instead of
silently answering) when `trust_score < 60` — doesn't require a majority
to act on, just the trust score itself.

| | Accuracy | Coverage |
|---|---|---|
| No intervention (all 20 accepted) | 60.0% | 100% |
| **Selective, on the 14 accepted** | **64.3%** | 70% |
| On the 6 abstained (not shown to the user) | 50.0% | 30% |

Of the 6 abstained questions: 3 were genuinely wrong (a correct
abstention) and 3 were actually right (a false alarm, an opportunity cost)
— a 50/50 split, a real but modest effect, on a small sample (n=20, only 6
abstentions). **This is the first point in the project where an
externally-computed signal actually changes behavior** (whether to answer
or not), not just observes it — even though the effect here is small and
needs re-measuring on more questions before it can be trusted.

## Next steps, if picked back up

- Align question IDs with `08-external-feedback/` to actually integrate the
  third signal (the verification flag), always `None` even in the live
  version today.
- Repeat the convergence sequence on a larger sample (100+ questions) and
  on Qwen3.5-9B, for a less noisy test.
- Selective abstention was measured over a single pass of 20 questions,
  with threshold=60 chosen without real tuning: repeat with a threshold
  tuned on a separate development set, and across more categories/models.
- Resolve the structural conflict found (margin used both in the trust
  score and in the "true majority" action gate): would need a margin
  signal independent of the one used for the trust score (e.g. different
  samples for the two purposes) to make the overwrite path usable too, not
  just abstention.
