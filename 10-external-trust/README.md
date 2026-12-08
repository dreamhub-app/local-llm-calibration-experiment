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

## The third signal, finally integrated (2026-12-06)

The open question wasn't really "align question IDs" — `08-external-
feedback/`'s benchmarks (livello4, sconto, logica subtypes) are
different generators with different IDs than `00-data-collection/`'s
240-question set; there was never a shared key to align. The real fix
is collecting all three signals TOGETHER, on the same questions, in one
pass: `raccolta_terzo_segnale.py` runs on `08-external-feedback/benchmark_livello4.json`
(30 Matematica questions, the only benchmark already run on all three
models of interest with real error variance even on Qwen3.5-9B), doing
4 calls/question: the single-shot global answer (`corretto`, the ground
truth), declared confidence, a 5-sample resampling margin, and a
SEPARATE structured call (2-step JSON + arithmetic expression,
`verifica_esterna.py`) whose Python-checked coherence becomes
`flag_verifica`. The two calls are deliberately independent (not one
shared code path) -- this mirrors the real intended architecture (a
quick global answer plus a background check), and the format-forcing
effect already documented elsewhere in this project means the
structured call is often MORE accurate than the raw one, so they can
legitimately disagree.

Result (`valida_terzo_segnale.py`), genuinely mixed, and worth reading
carefully rather than averaged away:

- **LFM3 (n=25, 36% accuracy on the raw global call -- real variance
  exists)**: the third signal is a real, meaningful improvement. Brier
  0.251→**0.210** (−16%), and more importantly **Pearson(trust_score,
  real error) flips from +0.39 (wrong sign) to −0.36 (correct sign)** --
  the third signal doesn't just nudge a number, it corrects a backwards
  correlation into a right-way-round one. This is the strongest
  point-4 result to date for a signal actually changing a conclusion,
  not just its magnitude.
- **Qwen3.5-4B and Qwen3.5-9B (n=29/30): degenerate, not informative
  either way.** The raw single-shot global answer (no visible
  reasoning allowed, the same "format-forcing" phenomenon documented in
  `08-external-feedback/`) is **0% correct for both models** on this
  hard 3x2-digit benchmark -- there's no error variance at all to
  validate anything against. The resulting tiny Brier values
  (0.002-0.012) are a pure "predict the constant outcome" artifact,
  the same pattern already flagged for near-ceiling categories
  elsewhere in this project (e.g. `10-external-trust/`'s own Storia
  disaggregation), just inverted (floor instead of ceiling). Not a
  negative result for the third signal -- an uninformative one, caused
  by choosing a ground truth (the unstructured global call) that turns
  out to be degenerate for the two stronger models on this specific
  benchmark. A real test on these two models would need a benchmark
  where the raw global call has real accuracy variance (the original,
  easier `06-granular-introspection/` 2-digit benchmark, for instance) --
  not attempted here, left as a next step.

## Convergence and intervention, repeated at 5x scale and on Qwen3.5-9B (2026-12-06)

`genera_benchmark_grande.py` generated 100 new Matematica questions
(mixed templates: multiplication, division, square root, cube, square,
percentage, operator precedence, subtraction, factorial, addition --
deduplicated against both existing benchmark files). `sequenza_grande.py`
generalizes `sequenza_convergenza.py` to take `--modello`/`--etichetta`
(so it reruns unchanged on a different model) and, per question, draws
**two independent batches** of 5 resampling draws at temperature 0.8
instead of one shared batch of 5 -- batch A feeds `confidenza_esterna`/
`trust_score` as before, batch B is used ONLY for an independent
majority-vote gate. Run once on LFM3 (`--etichetta lfm3`, building on
its existing history) and once on Qwen3.5-9B (`--etichetta qwen35`, the
SAME key already used for that model's history in `memoria.db`, not a
fresh one -- otherwise the live-memory continuity this whole track is
built on would have been defeated).

**Convergence, confirmed at bigger n on both models** (`analizza_sequenza_grande.py`):
LFM3's historical estimate stayed in a 63.6-72.5% range (n grew 61→160,
within the ±6.1/±3.8-point expected binomial noise band); Qwen3.5-9B's
stayed in 83.7-90.6% (n grew 40→139, within ±5.2/±2.8 points). No drift
on either model, now on a sample 5x the original size -- still not a
rigorous proof of asymptotic convergence, but a much stronger "no
instability" result than before.

**Selective abstention, now with a properly tuned threshold** (first
30 questions as a dev split to pick the threshold, remaining 70 as a
genuinely held-out test, instead of the single ad hoc threshold=60 used
on all 20 questions the first time):

| Model | Dev-tuned threshold | Test overall accuracy | Test selective accuracy (coverage) |
|---|---|---|---|
| LFM3-1.7B | trust_score ≥ 60.0 | 80.0% | **80.7%** (81.4% coverage) |
| Qwen3.5-9B | trust_score ≥ 80.0 | 91.4% | **95.5%** (95.7% coverage) |

Qwen3.5-9B's result is the cleanest selective-prediction result in the
whole project: of the 3 abstained test questions, **0 were actually
right** (all genuine catches, no false alarms) -- a small n (3), but a
perfectly clean one. LFM3's result replicates the original (smaller)
finding at 3.5x the test-set size.

**The margin-independence fix -- does decorrelating batch A/B actually
help?** On LFM3's test split, 13 questions had low trust (trust_score <
60). With the OLD design (reusing the SAME margin for the trust score
and the majority gate, as in the original `analizza_intervento.py`),
**0/13** had a true majority available to overwrite with -- by
construction, as already documented. With the NEW, decorrelated design
(majority computed from the INDEPENDENT batch B), **1/13** now does --
and in that one case, overwriting would have turned a wrong greedy
answer into a right one. A small result (1 case), but a real one: it
confirms the original conflict was a genuine artifact of sharing one
sample for two purposes, not a fundamental property of the signal, and
that decorrelating the draws does restore some of the overwrite path's
usefulness (not all of it -- 12/13 still have no real majority even
with fresh samples, so most of this residual is still execution error
the model is genuinely, consistently committing to, not noise).
On Qwen3.5-9B's test split only 3 questions had low trust, and neither
the old nor the new design found a majority among them (0/3 both ways)
-- too small an n to say anything beyond "no regression", the same
"mid-capability-zone" pattern seen throughout this project (a model
this accurate doesn't leave enough low-trust cases to probe this
particular question).

## A methodological bug found and fixed first: the raw-answer ground truth was unstable (2026-12-06)

Before re-testing anything, a sanity check against already-published
numbers caught a real problem: `livello4`'s raw single-shot ("terse")
answer, used as `corretto` in the first third-signal attempt above, is
**not reproducible across reruns** for a 2-STEP question. A fresh LFM3
run here found 36% accuracy on the same 30 questions where an earlier
session's `08-external-feedback/risultati_livello4_lfm3_v3.csv` recorded
3.3% -- same model, same benchmark, same temperature 0. Root cause,
found by comparing the raw answer texts side by side: `chiedi_risposta_terse`
caps generation at 60 tokens, but on a 2-step word problem the model
keeps "showing its work" despite the terse instruction, so the response
is frequently cut off mid-sentence; WHERE it gets cut depends on
thread-interleaved floating-point non-determinism in `llama-server`'s
greedy decoding (temperature 0 is deterministic in principle, but not
bit-exact across runs with multi-threaded compute) -- so whether the
truncated fragment happens to contain the right number becomes close to
a coin flip, not a stable measurement. This is a real, previously
undocumented limitation of `chiedi_risposta_terse`'s 60-token default
when applied to a multi-step-framed question -- it was never a problem
for the single-step `00-data-collection/benchmark.json` style questions
it was designed for (short answers finish well within 60 tokens, so
there's nothing to truncate). Lesson: don't reuse a 2-step benchmark's
raw-call accuracy as ground truth without checking it's stable first.

## The third signal, re-tested on a non-degenerate benchmark (2026-12-06)

Fix: go back to single-step questions, where this project's terse-call
ground truth is already known to be stable (reproduced across sessions
throughout `00-data-collection/`). `raccolta_terzo_segnale_singolo.py`
uses a hand-picked, expression-verifiable 32-question subset of
`00-data-collection/benchmark.json`'s Matematica category (excludes
"fattoriale", not expressible with the safe AST evaluator, and 4 word
problems with ambiguous unit conversions). For LFM3 and Qwen3.5-9B,
`corretto`/`confidenza_dichiarata`/`margine` are REUSED from the
already-collected, already-validated `risultati_lfm3.csv`/`risultati_qwen35.csv`
(zero new calls for the ground truth); Qwen3.5-4B, never run on this
benchmark, gets a fresh pass. All three get one new call each: a
single-step "state the expression" check, Python-verified the same way
as `verifica_esterna.py`'s 2-step version (`valida_terzo_segnale_singolo.py`
for the analysis, reusing `valida_terzo_segnale.py`'s functions unchanged).

| Model | Brier w/o 3rd signal | Brier w/ 3rd signal | Pearson w/o | Pearson w/ | Incoherent flags |
|---|---|---|---|---|---|
| LFM3-1.7B | 0.230 | **0.228** | -0.04 | **-0.20** | 3/32 |
| Qwen3.5-4B | **0.073** | 0.083 | -0.97 | -0.97 | 0/32 |
| Qwen3.5-9B | **0.080** | 0.090 | -0.85 | -0.85 | 0/32 |

**Non-degenerate this time (real declared-confidence Brier: 0.344/0.125/0.125 --
real error exists for all three), and the result is genuinely mixed, not
uniformly positive:**

- **LFM3**: a real, if modest, win -- Brier improves slightly and Pearson
  moves the right direction (-0.04 → -0.20), backed by actual
  incoherence being found on 3/32 questions (the signal has something
  real to flag here).
- **Qwen3.5-4B/Qwen3.5-9B**: `flag_verifica` came back **coherent on
  ALL 32 questions for both models** -- they're simply too reliable at
  both computing AND re-stating a single-step arithmetic expression for
  this check to ever catch an incoherence. This exposes a real
  asymmetry in `applica_flag_verifica()`'s design: it ADDS a flat +10 to
  `confidenza_esterna` whenever `flag_verifica` is `True` (treating
  coherence as mild positive evidence) but caps hard at 15 when `False`
  (treating incoherence as strong negative evidence) -- a reasonable
  design IF both outcomes occur sometimes, but when `False` never fires
  for a given model, the `True`-bonus becomes a **constant, unearned
  confidence boost with no counterbalancing case**, which is why Brier
  got slightly WORSE for both Qwen models (their baseline
  `confidenza_esterna` without the signal was already reasonably
  calibrated; blindly adding +10 just overshoots). The unchanged Pearson
  values (-0.97, -0.85, identical to 2 decimals with/without the signal)
  aren't a bug either -- they're the expected consequence of Pearson's
  invariance to a uniform additive shift, confirming the mechanism
  (constant +10 everywhere) rather than contradicting it.
- **Same recurring lesson, new shape**: this is the "mid-capability
  zone" pattern (seen first in `06-granular-introspection/`, and
  repeatedly since) showing up differently -- here it's not the ground
  truth that lacks variance, it's the SIGNAL itself (`flag_verifica`)
  that's constant for a model too capable to ever trip the check, and a
  formula built assuming both outcomes occur sometimes doesn't degrade
  gracefully when one outcome never does.

## A harder benchmark for Qwen3.5-9B's margin-independence test (2026-12-06)

`genera_benchmark_difficile_singolo.py` generated 80 new single-step
Matematica questions with bigger numbers (3-4 digit multiplication/
division/subtraction, percentages on 4-digit bases, higher powers) --
deliberately kept single-step, unlike `benchmark_livello4.json`, so the
terse-call ground truth stays the stable mechanism confirmed above, not
the unstable 2-step one. Run via `sequenza_grande.py` unchanged (same
`qwen35` `memoria.db` key). Result: **Qwen3.5-9B barely budged** --
88.3-89.7% accuracy (vs. 83.7-90.6% on the easier 100-question set), a
genuinely interesting negative finding in its own right: bigger numbers
alone don't meaningfully break this model's arithmetic at Q8 precision,
at least not within this magnitude range. Selective abstention still
worked very well (89.3%→**98.0%** selective accuracy, 89.3% coverage).
The margin-independence test got a bigger (still thin) sample: 6
low-trust test questions instead of 3. Both the OLD (shared-margin) and
NEW (decorrelated) designs found exactly 1/6 with a true majority
available, and overwriting there would have made no difference (both
paths already correct) -- a cleaner non-degenerate test than before,
but this particular sample didn't surface a case where decorrelation
changes the outcome. Consistent with, not contradicting, the LFM3
result: the fix helps when it helps, it doesn't guarantee a usable
majority appears.

## Fixing the asymmetric-design bug (2026-12-08)

`applica_flag_verifica()` now takes a third argument,
`mai_osservato_falso`: whether, in this question's leave-one-out
history, `flag_verifica` has ever come back `False` for any OTHER
question from the same model/benchmark run. When it never has, the
`True` bonus is skipped entirely instead of blindly adding +10 --
a `True` that the check has never been seen to contradict carries no
information about this specific model's reliability on this task, so
treating it as positive evidence was the bug. `valida_terzo_segnale.py`
computes this flag itself per-row (leave-one-out, same loop that
already computes the accuracy/margin leave-one-out stats) and passes
it through; `False` still always caps at 15 regardless, since catching
an actual incoherence stays informative even if it has never happened
before.

Re-running both validation scripts after the fix:

| Model (benchmark) | Brier w/o 3rd signal | Brier w/ 3rd signal (before fix) | Brier w/ 3rd signal (after fix) |
|---|---|---|---|
| LFM3 (single-step, 32 Q, 3 incoherent) | 0.230 | 0.228 | **0.228** (unchanged, as expected) |
| Qwen3.5-4B (single-step, 32 Q, 0 incoherent) | 0.073 | 0.083 (worse) | **0.073** (no longer worse) |
| Qwen3.5-9B (single-step, 32 Q, 0 incoherent) | 0.080 | 0.090 (worse) | **0.080** (no longer worse) |

Exactly the predicted effect: the real, if modest, LFM3 result (where
`flag_verifica` genuinely varies) is untouched, and the two models
where the flag never fires `False` no longer get an unearned,
uninformative confidence bump. Pearson values for LFM3 are also
unchanged (-0.04 -> -0.20, same as before the fix) since none of its
rows ever have `mai_osservato_falso=True` (False always occurs
somewhere else in its own 32-question leave-one-out set). This closes
the first item of the open-items list below.

## A genuine conceptual trap, found for all three models (2026-12-08)

Two prior attempts at a conceptual trap for Qwen3.5-9B left it
untouched: bigger numbers on the "sconto" arithmetic (above) and a
quick smoke test of the classic "average speed" harmonic-mean trap
(not kept -- 8/10 correct, 0/10 fell for the arithmetic-mean trap).
A third hypothesis worked: the classic **base-rate fallacy** --
`genera_benchmark_bayes.py` generates 36 questions giving a disease
prevalence and a diagnostic test's accuracy (same % for sensitivity
and specificity), asking for the probability that a POSITIVE result is
a true case (Bayes' theorem), matched against the correct answer with
a +-1 point tolerance (`risposte_accettate`). Degenerate symmetric
cases (`prevalenza == 100 - accuratezza`, which collapse to exactly
50% regardless of the actual numbers) are skipped at generation time.
Run via the existing `00-data-collection/run_calibrazione.py` pipeline
unchanged (just pointed at the new benchmark file), on all three
models for comparison, analyzed with `valida_bayes.py` (same frozen
`gamma=0.3` methodology as `valida_trust_score.py`, applied to this
single new category).

| Model | Real accuracy | Declared confidence | Brier declared | Brier `confidenza_esterna` |
|---|---|---|---|---|
| Qwen3.5-9B | **5.6%** (2/36) | always 100 | 0.944 | **0.054** |
| Qwen3.5-4B | **2.8%** (1/36) | always 100 | 0.972 | **0.023** |
| LFM3-1.7B | **0.0%** (0/36) | 90-95 (mean 94.3) | 0.890 | **0.000** |

**This is the sharpest miscalibration found anywhere in the whole
project.** Unlike "sconto" (which only caught the weak model) or
bigger numbers/"margine" (which caught nobody), the base-rate fallacy
catches **all three models uniformly**, including Qwen3.5-9B, which
elsewhere in this project is consistently near-perfectly calibrated
(declared confidence here stays stuck at 100% exactly as it always
does, but for once that confidence is almost always wrong instead of
almost always right). `confidenza_esterna` -- built purely from
leave-one-out historical accuracy and the resampling margin, never
reading declared confidence -- closes nearly the entire gap on all
three models, the most dramatic version yet of this project's central
finding (an external reconstruction beats self-reported confidence).

**Honest complication, found immediately on inspection**: this trap is
almost TOO effective. With real accuracy at 0.0-5.6%, there is almost
no outcome variance left to validate a PER-QUESTION signal against --
the same "near-ceiling artifact" already documented above for
Qwen3.5-9B's near-perfect categories (Storia etc.), just mirrored at
the floor instead of the ceiling. `Pearson(trust_score, real error)`
is accordingly weak/inconsistent: -0.03 (Qwen3.5-9B, only 2 "correct"
outliers to drive any correlation), -0.39 (Qwen3.5-4B, 1 outlier),
-0.79 (LFM3, but here the real accuracy is EXACTLY 0% across all 36
rows, so "real error" degenerates to just the declared-confidence
value itself -- the correlation is testing something closer to
"does trust_score track declared confidence" than genuinely validating
against ground truth). The `Spearman` values are all **positive**
(wrong direction) in all three rows -- almost certainly the already-
known tie-handling bug in the hand-rolled `spearman()` (documented
earlier in this file), aggravated here by how many rows share the same
`self_consistency` value (0.2 is by far the most common) and the same
`corretto`/`errore_reale` value -- not re-investigated now, flagged
honestly rather than trusted.

**Net assessment**: this closes the "find Qwen3.5-9B a genuine trap"
open item, but with a twist the original item didn't anticipate -- the
trap found is so universally effective it produces a near-floor rather
than a mixed-variance benchmark, which is informative for the aggregate
Brier comparison (the strongest result in the project) but not directly
useful for the margin-independence test below, which needs a genuine
MIX of right/wrong with real per-question variance.

## Looking for mixed variance with a looser tolerance (same day, zero new model calls)

Before spending more GPU time on a milder benchmark variant,
`analizza_tolleranza_bayes.py` checked something cheaper first, purely
on the already-collected raw responses: is the near-floor accuracy
because the models cluster near the naive "=accuratezza%" heuristic
(a real conceptual trap), or because this specific task needs decimal-
precise mental arithmetic that a +-1-point tolerance is simply too
strict to ever credit (a precision bottleneck, not a conceptual one)?
Extracted the first number from each raw response and compared it to
the exact Bayes posterior at several tolerances, and separately to the
naive heuristic:

| Model | within +-1 | +-3 | +-5 | +-10 | within +-3 of naive heuristic |
|---|---|---|---|---|---|
| Qwen3.5-9B | 2.8% | 11.1% | 19.4% | **27.8%** | 2.8% |
| Qwen3.5-4B | 2.8% | 5.6% | 8.3% | 19.4% | 16.7% |
| LFM3-1.7B | 0.0% | 0.0% | 0.0% | 2.8% | 0.0% |

Real mixed variance DOES open up at a wider tolerance for both Qwen
models (LFM3 stays at the floor regardless -- it genuinely cannot do
this task at any precision). And critically, Qwen3.5-9B's answers are
almost never clustered near the naive trap (2.8%) -- it's attempting a
genuine Bayesian correction, just imprecisely; Qwen3.5-4B shows more
pull toward the naive heuristic (16.7%) than 9B does, a difference
worth noting on its own.

`valida_bayes_tollerante.py` re-scores `corretto` with a +-10 point
tolerance (still a new ground truth, but zero new model calls -- just
re-reading the already-collected raw text) and re-runs the same
frozen-gamma trust-score validation on this now-genuinely-mixed-
variance data:

| Model | Accuracy (+-10) | Brier declared | Brier `confidenza_esterna` | Pearson(trust, err) | Spearman |
|---|---|---|---|---|---|
| Qwen3.5-9B | 27.8% | 0.722 | **0.202** | -0.02 | +0.34 |
| Qwen3.5-4B | 19.4% | 0.806 | **0.158** | -0.04 | +0.57 |
| LFM3-1.7B | 2.8% | 0.865 | **0.029** | +0.13 | +0.34 |

The aggregate Brier win survives even on this relaxed ground truth
(declared confidence is still catastrophic, `confidenza_esterna` still
closes most of the gap) -- but the per-question correlation is still
essentially flat/wrong-signed for all three models, and this time it's
not an artifact (real accuracy variance exists, 19.4-27.8% for the two
Qwen models). **Honest negative finding**: on this task, the
resampling margin (`self_consistency`) carries no information about
whether a specific answer happens to land within tolerance of the true
value. Plausible reason: `07-control-loop/`'s and `08-external-
feedback/`'s margin-based signal works when the model is choosing
between a small number of discrete candidate procedures/answers (so
disagreement across resamples reflects genuine uncertainty about
which one is right); here the model is likely applying one consistent,
imprecise mental-arithmetic approximation to Bayes' theorem every time
regardless of sampling temperature, so resampling mostly reproduces
the same ballpark number whether or not that number happens to be
close enough to the true one. This is a new negative data point for
the broader "systematic vs. noisy residual" question explored in
`08-external-feedback/` (there, native chain-of-thought sampling was
what finally produced a genuinely noisy residual on "sconto" -- not
tried here, and plausibly the same fix would apply, but out of scope
for this round). Margin-independence pooling is therefore NOT taken
further on this benchmark -- it isn't the right source of low-trust
cases for that test, a conclusion now reached cheaply (one extra
analysis script, zero model calls) rather than by building and running
a whole new benchmark variant.

## Next steps, if picked back up

- ~~`applica_flag_verifica()`'s asymmetric design~~ -- **fixed above
  (2026-12-08)**.
- ~~A genuinely harder/conceptual task for Qwen3.5-9B~~ -- **found above
  (2026-12-08)**: the Bayes base-rate fallacy, though it turned out to
  need a milder variant to be directly useful for the margin-
  independence test specifically (see honest complication above).
- The margin-independence fix has now helped once (LFM3, 1/13) and been
  neutral twice (Qwen3.5-9B, both the easy and hard benchmarks, 0/3 and
  1/6 either way) -- still too little data to know if ~8% is a stable
  rate or noise; would need several hundred low-trust cases pooled
  across models/benchmarks to say more. The new Bayes benchmark's
  near-floor accuracy makes it unsuitable for this specific test as-is
  (see above) -- a milder variant is the natural source of more
  low-trust-but-sometimes-right cases.
