# Point 2 — a control loop that acts on the signal

Builds on `../06-granular-introspection/`: there, per-step self-consistency
proved to be a good *localization* signal (on Qwen3.5-4B, 7/8 = 88% of
cases with exactly one wrong step out of two). Here the loop closes: not
just measuring the signal, but doing something with it — if a step is "at
risk", act on that step instead of the whole chain.

## Idea and first (naive) version: overwrite with the vote

`esegui_controllo.py` solves every 2-step question of the already-used
benchmark (`../06-granular-introspection/benchmark_passi.json`) three ways
on the same data:
- **greedy**: a single temperature-0 sample (the usual baseline).
- **voto_sempre** (always-vote): majority vote over 5 samples at
  temperature 0.8, on EVERY step (upper accuracy bound, maximum cost:
  always requires full sampling).
- **controllo (v1, naive)**: majority vote ONLY on steps the agreement
  fraction flags as "at risk" (below `--soglia`, default 0.6), greedy
  elsewhere — the original idea for point 2.

### Result v1 (2026-12-01, Qwen3.5-4B, 60 questions): negative, but informative

| Variant | Final-step accuracy |
|---|---|
| Greedy (baseline) | 71.7% |
| Control v1 (naive) | 66.7% |

Naive control **makes accuracy worse**. Looking at every case one by one:
**all 16 steps flagged "at risk" had agreement ≤ 0.5** — i.e. at most 2 out
of 5 samples agreeing, never a real majority. At that level of disagreement
the vote's "winner" is often just a noisy plurality among different
answers, no more reliable than greedy: on 7 steps where greedy was already
right, the vote broke 4 of them (57%); on 9 where greedy was wrong, the
vote fixed only 2 (22%). Net: 4 regressions against 2 corrections.

**Lesson**: self-consistency localizes well *that* a step is at risk
(point 1), but at that level of disagreement the vote itself is too noisy
to also be the fix — "flagging risk" and "knowing what the right answer
is" are two different problems, and the second one needs more samples than
are enough for the first.

## Second version: escalation + a true majority before acting

Same infrastructure, changed decision logic: when a step is "at risk" from
the first pass (5 samples), **before overwriting greedy**, the same
question is sampled `--n-escalazione` more times (default 5, so 10 total
samples in the combined pool), and greedy is overwritten only if the
combined pool shows a **true majority** (fraction > `--soglia-voto`,
default 0.5) — otherwise the step stays flagged "at risk" but greedy is
left untouched. Escalation only runs on questions with at least one
already-flagged step, so the extra cost stays limited to the minority of
cases flagged in the first pass (here 13.3% of steps).

### Result v2 (2026-12-01, Qwen3.5-4B, 60 questions, independent run)

| Variant | Final-step accuracy |
|---|---|
| Greedy (baseline) | 71.7% |
| Always-vote (1 pass, 5 samples) | 81.7% (very noisy: in the previous run it was 71.7% with the exact same protocol — see note below) |
| Control v1 (naive, re-measured on this run) | 71.7% (3 corrections, 3 regressions: they cancel out) |
| **Control v2 (escalation + true majority)** | **73.3%** (1 correction, **0 regressions**) |

Of the 16 at-risk steps, escalation found a true majority in only 3 cases
(the other 13 stay "at risk, not corrected" even after 10 samples — the
model is genuinely split, not just unlucky sampling). But in those 3 acted
cases, zero regressions (vs. 3-4 for the naive version) and a net gain,
however small.

**Note on noise**: `voto_sempre` changed from 71.7% to 81.7% between two
identical runs (same model, same benchmark, same temperature) purely from
the randomness of temperature-0.8 sampling with only 5 samples — a
reminder that with such a small n, the majority vote itself is a noisy
estimate, not just the agreement signal. The comparison should be read as
a "first qualitative indication", not a precise effect size — more runs
(or a larger benchmark) would be needed for a stable number.

## Conclusion for point 2

A control loop acting on the per-step self-consistency signal works better
if it **doesn't trust a weak plurality**: the signal correctly tells you
*where* to look, but deciding *what* to do there needs more sampling (or a
different kind of intervention) before overwriting the greedy answer —
otherwise you risk introducing as many new errors as you fix. With
selective escalation the cost stays low (only on 13% of steps) and the net
result is positive, though modest and measured on only a couple of runs.

## Limits / next steps

- Only a couple of runs on a 60-question benchmark: v2's effect size
  (+1.6 points) shouldn't be considered stable, only the sign (no
  regressions) looks more solid than v1's.
- Most "at risk" steps (13/16 here) stay unresolved even with escalation —
  the model is often genuinely split between two answers, not just a
  victim of unlucky sampling. Increasing `--n-escalazione` further might
  help, probably with diminishing returns; an alternative is an
  intervention other than plain resampling (e.g. a targeted re-ask with a
  more direct prompt, just for that step) for steps that stay without a
  majority.
- Not yet tried on LFM3 or Qwen3.5-9B: from point 1 we know localization
  itself is barely informative on LFM3 (58%) and on Qwen3.5-9B there's
  almost no material to act on (too few errors) — replicating here would
  add little informational value, consistent with the "mid capability
  zone" already documented in `06-granular-introspection/README.md`.
