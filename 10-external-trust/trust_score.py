#!/usr/bin/env python3
"""Roadmap point 4, second path (the first, 09-meta-meta/, asked the
model to talk about itself in natural language -- and that always
breaks down there: mechanical copying of a number, position bias,
domain stereotype, unanchored noise. Here NOTHING is asked of the
model: the score is computed by an external orchestrator, from signals
already measured elsewhere in the project, zero textual introspection.

Two distinct quantities, not to be confused:

- confidenza_esterna(q): an external RECONSTRUCTION of "how much to
  trust that this answer is correct", computed from (a) the category's
  historical accuracy (05-memory/, here recomputed leave-one-out from
  the original CSVs so as not to validate on the same data used to
  build the estimate) and (b) the resampling agreement margin (already
  in 00-data-collection/, self_consistency column -- how clear-cut the
  majority is, not just what it is). Plays the same role as the
  model's declared confidence: evaluated with the same Brier score, for
  a direct comparison with the numbers already known (baseline/Platt/
  composite).

- trust_score(q): how much the model's own judgment (ITS declared
  confidence) agrees with the external reconstruction. Answers the
  original question ("how much to trust the model's judgment") without
  ever asking it: it's low exactly when the model declares itself
  confident but the external reconstruction isn't (or vice versa).

A third signal, the external-verification incoherence flag
(08-external-feedback/), is accounted for in the formula but optional:
that folder's benchmarks don't share question IDs with
00-data-collection/'s, so here it's always None. Integrating it
requires aligning the question IDs, left as a future extension (see
README.md)."""
from __future__ import annotations


def clip(x, lo=0.0, hi=100.0):
    return max(lo, min(hi, x))


def confidenza_esterna(accuratezza_storica_pct, margine, margine_medio_categoria, gamma):
    """accuratezza_storica_pct: the category's real historical accuracy (0-100),
    computed WITHOUT including the current question (leave-one-out).
    margine: this question's self_consistency (0-1, agreement fraction on the
    most frequent answer across an independent resampling).
    margine_medio_categoria: average self_consistency over the OTHER questions
    in the same category (leave-one-out), used as a reference -- a margin
    above the category average raises the estimate, one below lowers it.
    gamma: how much weight to give the margin's deviation (tuned by grid
    search, see valida_trust_score.py)."""
    scostamento = margine - margine_medio_categoria
    return clip(accuratezza_storica_pct + gamma * scostamento * 100)


def applica_flag_verifica(stima_pct, flag_verifica, mai_osservato_falso=False):
    """flag_verifica: None (domain not verifiable / not aligned), True
    (Python verified the procedure and it was coherent), False
    (verification flagged an incoherence). When available this is
    direct evidence, not a proxy: it outweighs the other two signals.

    mai_osservato_falso: whether, in this model/category's leave-one-out
    history, `flag_verifica` has ever come back False for any OTHER
    question. If it never has, a `True` on this question is not evidence
    of anything -- the check has never been seen to discriminate for this
    model, so the model is simply too reliable at this task for the check
    to ever trip. Skip the bonus in that case rather than apply a
    constant, unearned confidence boost (found empirically on
    Qwen3.5-4B/9B's single-step Matematica benchmark, where flag_verifica
    was True 32/32 times and the blind +10 made the Brier score slightly
    WORSE -- see 10-external-trust/README.md's "asymmetric design" note).
    A `False` always stays strong negative evidence regardless: catching
    an actual incoherence is informative even if it has never happened
    before."""
    if flag_verifica is None:
        return stima_pct
    if flag_verifica is False:
        return min(stima_pct, 15.0)
    if mai_osservato_falso:
        return stima_pct
    return clip(stima_pct + 10.0)


def trust_score(confidenza_dichiarata_pct, confidenza_esterna_pct):
    """How much the model's DECLARED confidence agrees with the external
    reconstruction. 100 = they coincide, 0 = maximum possible distance
    (100 points). Note: being an absolute difference, it's scale-invariant
    under any multiplicative constant applied to both sides -- it has no
    parameters to tune."""
    return clip(100.0 - abs(confidenza_dichiarata_pct - confidenza_esterna_pct))
