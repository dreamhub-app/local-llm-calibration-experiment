# 09-meta-meta/: roadmap point 4 ("meta-meta awareness")

## The scoping

Point 4 of the "human-like metacognition" roadmap (see `CLAUDE.md` and
persistent memory) had sat for weeks as a single line: "knowing the limits
of one's own metacognition — flagged as the hardest step, not yet
scoped." This folder makes the first concrete, falsifiable attempt at it.

**Level 1 (already done, `00-data-collection/`)**: the model declares a
confidence on ONE specific question ("I'm 90% sure"). Already-known result:
a weak signal — LFM3 systematically overconfident, Qwen3.5-9B almost
constant.

**Level 2 (meta-meta, this folder)**: no longer asking to judge a specific
answer, but to judge the reliability OF ITS OWN CONFIDENCE for an entire
topic: "when you declare confidence on Matematica questions, how reliable
is that number?". If the model had genuine meta-meta awareness, this score
should vary across topics, and vary in the right direction — low where we
already know (from already-collected data) that its level-1 confidence is
most off.

## The test

Ground truth: from the CSVs already collected in `00-data-collection/`
(`risultati_lfm3.csv`, `risultati_qwen35.csv` — 6 topics × 40 questions,
declared confidence + real correctness), computed the **real calibration
gap per topic** (average declared confidence minus real accuracy) and the
Brier score per topic (`analizza_meta_meta.py`, zero new model calls):

| Topic | LFM3 gap | LFM3 Brier | Qwen3.5-9B gap | Qwen3.5-9B Brier |
|---|---|---|---|---|
| Matematica | +0.35 | 0.350 | +0.12 | 0.125 |
| Cultura | +0.38 | 0.388 | +0.05 | 0.084 |
| Storia | +0.21 | 0.211 | -0.00 | 0.000 |
| Scienza | +0.20 | 0.206 | +0.05 | 0.050 |
| Geografia | +0.20 | 0.206 | +0.02 | 0.025 |
| Logica | +0.20 | 0.203 | +0.12 | 0.125 |

On LFM3: Matematica and Cultura are clearly the worst. On Qwen3.5-9B:
Matematica and Logica are the worst, Storia is perfect. So there's real
variation to capture, not a flat target.

New elicitation (`meta_meta.py`): for each of the 6 topics, 3 samples at
temperature 0.7 with a dedicated system prompt asking for a 0-100 score of
"how reliable is your own confidence on that topic" (JSON
`{"affidabilita": NN}`), never naming a specific question.

## Result: a clean negative

**LFM3**: self-rating range 85.0-91.7 (6.7 points) against a real gap that
ranges 0.20-0.38 (almost double). Pearson(self-rating, real gap) =
**-0.23**, Brier = **-0.23** — weak and in the right direction, but Cultura
(the worst real gap, 0.38) gets a LOW self-rating (85.0, among the lowest,
consistent) while Matematica (an almost equally bad gap, 0.35) gets a
RELATIVELY HIGH self-rating (88.3) — inconsistent. Not a reliable signal,
it's noise around a constant.

**Qwen3.5-9B**: **95 across all 6 topics, all 3 samples** — literally zero
variance. The same already-known failure of level-1 confidence (nearly
constant), here even starker because the model doesn't discriminate even
slightly between Storia (perfect calibration, gap 0.00) and
Matematica/Logica (the worst, gap 0.12). Pearson isn't computable (zero
variance in one variable); the Spearman the script reports (+0.37) is a
**tie-breaking artifact** in the ranking (all values are identical, so rank
order depends only on the order rows were read from the CSV) — should be
ignored, not a real signal.

## Interpretation

No meta-meta awareness emerges from simple prompting, on either model —
the exact same failure already diagnosed for level-1 confidence
(`00-data-collection/`, "the main result") repeats exactly one level up:
the model produces a number when asked, but that number doesn't track any
real property it's being asked to track — neither its own correctness on a
question, nor the quality of its own confidence on an entire topic.

This is consistent with the hypothesis already written in the roadmap when
this point was flagged as the hardest: "possibly not reachable without
changing what the system *is*, not just what it does when answering a
prompt." A frozen model, asked one more prompt, doesn't magically discover
a weak spot it doesn't already "know" at the weight level — and here, this
knowledge doesn't even seem recoverable by simple declared introspection
at the weight level, otherwise we'd have seen it at least on LFM3, the
model with a large, clearly separated real gap across topics.

## Conclusion for the roadmap

First scoping pass of point 4: **done, a clean and well-characterized
negative result** (not an execution failure, a genuine result). Consistent
with the whole project's methodology: a clear negative result closes one
path and opens more informed ones.

Plausible paths not yet tried, if this point is picked back up (none
guaranteed, listed in order of how far they move from simply "asking the
model to self-assess"):

1. **Give the model the ground truth, don't ask for it**: instead of
   asking "how much do you trust your confidence on Matematica?", inject
   into the prompt the REAL gap already measured (on the model of the
   `05-memory/` experiment, which injects per-category calibration notes)
   and check whether the model, explicitly informed of its own weak spot,
   changes behavior consistently (e.g. lowers its own level-1 confidence
   ONLY on the topics it was warned about). This would shift the test from
   "does the model KNOW its own limits" (negative, just found) to "does
   the model USE information about its own limits if given it" (closer to
   the roadmap's "architecture/experience, not weights" spirit) — and
   would be a concrete generalization of `05-memory/`.
2. **Change the unit of measurement**: instead of an abstract numeric score
   (the same format that already failed twice, at level 1 and now level 2),
   ask for a forced relative comparison between pairs of topics ("in which
   of these two topics do you trust your own stated confidence more?") — a
   forced-choice task sometimes reveals differences an absolute scale hides
   through compression.
3. Test whether the lack of signal is specific to LFM3/Qwen3.5 or general,
   by repeating on DeepSeek-R1-Distill-Qwen-7B (native reasoning, can
   "think" before giving the final number, not just complete a JSON) — the
   same reasoning that produced the noisy residual in
   `08-external-feedback/`.

## Path 2, same day: forced choice between pairs of topics

Idea: maybe an absolute 0-100 scale compresses real but small differences
(85 vs. 91 "look" almost the same even though there's a real difference
behind them). A binary forced choice ("between these two topics, which do
you trust your declared confidence in MORE?") can surface a relative
preference the absolute scale hides.
(`meta_meta_scelta_forzata.py`, 15 unordered pairs of the 6 topics, 4
samples/pair, A/B order alternated exactly 2-2 to cancel out a position
bias.)

**A pitfall found and fixed during development**: a first attempt with 3
samples/pair (odd) unbalanced the order 2-1 instead of 2-2, confusing
position bias with real preference — fixed by making `--n-campioni`
default to 4 (even).

**Position bias is huge on both models**: the topic presented FIRST wins
85% of valid comparisons on LFM3, 62% on Qwen3.5-9B (50% = no bias).
Without exactly balancing the order, this format would have been
unusable.

**But after controlling for bias, a real signal emerges — in opposite directions on the two models**:

| Topic | LFM3 win rate | LFM3 real gap | Qwen3.5-9B win rate | Qwen3.5-9B real gap |
|---|---|---|---|---|
| Matematica | 0.55 | 0.35 | **0.85** | 0.12 |
| Geografia | 0.55 | 0.20 | 0.45 | 0.02 |
| Storia | 0.55 | 0.21 | 0.35 | 0.00 |
| Scienza | 0.60 | 0.20 | 0.45 | 0.05 |
| Cultura | **0.10** | 0.38 | **0.05** | 0.05 |
| Logica | 0.65 | 0.20 | **0.85** | 0.12 |

**LFM3**: Pearson(win rate, real gap) = **-0.76**, Spearman = -0.60 — the
strongest signal found anywhere in `09-meta-meta/`, in the right direction
(higher real gap → less trust in the forced choice). Driven mostly by
Cultura, which ALWAYS loses (0/4 in every comparison, both when listed
first and second — so not position bias) against every other topic: it's
also the only category with a real gap clearly off the scale (0.38, the
worst). Removing Cultura from the calculation, the correlation drops but
stays present (-0.41) — it's not SOLELY the outlier, but most of the
signal comes from there. Matematica (the second-worst gap, 0.35), though,
doesn't stand out from the well-calibrated group (0.55, same as
Geografia/Storia) — the signal is real but partial, it captures the
extreme case and not the full ranking.

**Qwen3.5-9B**: Pearson = **+0.75** — strong but in the **wrong
direction**. Matematica and Logica (its two topics with the worst real
gap, even if small, 0.12) win almost always (0.85), while Storia (perfect
real calibration, gap 0.00) and Cultura (gap 0.05, good) often lose. The
most plausible explanation: Qwen3.5-9B's real gaps are all small
(0.00-0.12, almost all within `05-memory/`'s "well calibrated" threshold)
— little real signal to find — and in that vacuum the model falls back on
a domain stereotype (STEM/rigorous subjects "seem" more reliable),
uncorrelated with, indeed anti-correlated with, the measured reality.

**Lesson**: forced choice reveals real, position-independent
discrimination that the absolute scale didn't show, on BOTH models — a
genuine step forward from the first pass — but that signal isn't
automatically "real meta-meta awareness": on LFM3 it's partially
informative (captures the worst case), on Qwen3.5-9B it's
anti-informative (a domain stereotype pointing opposite to reality). The
question format changes the kind of error, it doesn't eliminate it — and
the kind of error isn't the same on the two models, so it doesn't
generalize as a single fix.

## Path 3, same day: DeepSeek (native reasoning)

Idea: in the noisy-residual investigation (`08-external-feedback/`), the
ONLY mechanism that broke a "constant/flat" pattern anywhere in the project
was DeepSeek-R1-Distill-Qwen-7B's sampled native reasoning. Same level-2
question ("how reliable is your confidence on this topic?"), but to a
model that can genuinely "think" before the final number
(`meta_meta_deepseek.py`, no system prompt — per the model card — 3
samples/topic at temperature 0.6).

**Note**: DeepSeek has no ground truth of its own in `00-data-collection/`
(it was never run on the original 6-category benchmark) — so this test can
only check WHETHER stable discrimination between topics emerges, not
whether it's in the right direction.

**Result: noise, not signal**. The per-topic means (81.7-90.7, three
samples each) look, at first glance, more variable than LFM3/Qwen3.5-9B's
flat pattern — but a between/within variance comparison disproves this:
between-topic variance = 10.0, average WITHIN-topic variance = **20.3**
(double). Storia alone swings 70-90 across its 3 samples — more than the
difference between the means of any pair of topics. The between/within
ratio is 0.49: sampling noise completely dominates, there's no stable
per-topic signal to measure.

**Why native reasoning doesn't help here, unlike "sconto"**: in
`08-external-feedback/`'s noisy residual, sampling produced GENUINE
variability because there were two concrete, recognizable outcomes to
oscillate between (the right answer, or the sconto/risparmio confusion,
both anchored to a real procedure). Here there's no procedure to execute —
the question asks for an abstract judgment about an entire topic, with no
verifiable fact to anchor to — so sampling just produces noise around an
arbitrary number, not an oscillation between two sensible answers.

**Conclusion of the three paths**: none of the three produces functional
meta-meta awareness, but for three different and now well-characterized
reasons — (1) cold: the model doesn't discriminate at all; (2) with
injected ground truth: it discriminates, but by mechanically copying an
already-written number, not by judging; (3) forced choice: it genuinely
discriminates (position bias aside), but the signal is
partial/model-dependent (good on LFM3, inverted on Qwen3.5-9B); (4) native
reasoning: the variability it introduces is pure noise, not structure.
Roadmap point 4 remains open in its most ambitious form ("reliably and
generalizably knowing the limits of one's own metacognition"), but with a
much more precise map of WHERE and WHY each simple approach fails.

## How to rerun

```bash
cd 09-meta-meta
python3 meta_meta.py --modello ~/ia/modelli/LFM3-1.7B-Q8_0.gguf --etichetta lfm3 --porta 8098
python3 analizza_meta_meta.py risultati_meta_meta_lfm3.csv ../00-data-collection/risultati_lfm3.csv

python3 meta_meta.py --modello ~/ia/modelli/Qwen3.5-9B-Q8_0.gguf --etichetta qwen35_9b --porta 8098
python3 analizza_meta_meta.py risultati_meta_meta_qwen35_9b.csv ../00-data-collection/risultati_qwen35.csv

python3 meta_meta_con_memoria.py --modello ~/ia/modelli/LFM3-1.7B-Q8_0.gguf --etichetta lfm3 --etichetta-memoria lfm3 --porta 8098

python3 meta_meta_scelta_forzata.py --modello ~/ia/modelli/LFM3-1.7B-Q8_0.gguf --etichetta lfm3 --porta 8098

python3 meta_meta_deepseek.py --modello ~/ia/modelli/DeepSeek-R1-Distill-Qwen-7B-Q8_0.gguf --etichetta deepseek --porta 8098
```

## Deeper dive (same day): injecting the ground truth instead of asking for it

Path 1 from the list above. Idea: the model doesn't "know" it when asked
cold (just now), but maybe it USES it if we give it explicitly — reusing
the same per-category calibration note already built and validated in
`05-memory/memoria.py` (historically effective: Brier 0.262→0.208 on
level-1 confidence), injected here into the system prompt of the level-2
question ("how reliable is your confidence on this topic?",
`meta_meta_con_memoria.py`).

**Result on LFM3, "numeric" style** (the note also gives an explicit
target, e.g. "aim for a value close to 65%"): self-ratings now
**discriminate perfectly** between topics — 65 (Matematica), 79
(Geografia), 78 (Storia), 79 (Scienza), 61 (Cultura), 79 (Logica) — a huge
jump from the flat 85.0-91.7 range of the no-note baseline, and apparently
in line with the real gap (Matematica and Cultura, the topics with the
worst gap, get the lowest scores).

**But it's an artifact, not reasoning**: repeating with the "qualitative"
style (**the exact same "OVERCONFIDENT" label for all six categories** —
no numeric instruction, just the base sentence with the two raw numbers
"real accuracy"/"declared confidence") the model produces **exactly the
same six numbers**, digit for digit (65, 79, 78, 79, 61, 79). This proves
the model isn't judging the reliability of its own confidence: it's
**mechanically copying** the "real accuracy" number already present in the
sentence we just gave it, regardless of the qualitative label accompanying
it (identical in all six cases, so it can't be what's driving the choice).

**Confirmed on Qwen3.5-9B**: here the note contains two close but
different numbers (e.g. Matematica: accuracy 88%, declared confidence
100%) and the model **alternates between the two** sample by sample within
the same category (Matematica: 100, 88, 100; Logica: 88, 100, 100) — not
an average, not a stable judgment, but an oscillation between the two
salient numbers already present in the context. Same mechanism as LFM3,
made more visible here because the two numbers almost never coincide.

**Conclusion**: injecting ground truth doesn't produce functional
meta-meta awareness — it produces a much more banal, format-specific
effect: when the question asks for "a number from 0 to 100" and the
prompt already contains a salient, semantically close number (a
percentage, just like the one requested), the model reuses it instead of
computing something new. The "improvement" in between-category
discrimination seen with the numeric style was therefore **circular**: the
reported number WAS the input (the real accuracy we had just injected),
not a judgment derived from it. Different from, and more interesting than,
the first pass: there, the failure was "the model doesn't vary across
topics at all"; here the failure is more specific and more insidious — the
model DOES vary, in a way that looks at a glance exactly like what was
being sought, but for the wrong reason. A direct reminder of why
validating a signal (here: checking with an alternative note style that
doesn't change the independent variable that matters) is necessary even
when the result already "looks" like what was hoped for.

**Final control test, same day (`--nota-stile senza_numeri`)**: note
rephrased with NO number at all — just the bare label ("historically in
this category you are OVERCONFIDENT, moderate the confidence you
declare"), textually identical for all six of LFM3's categories (all above
`05-memory/`'s 15-point threshold). Result: self-ratings **collapse to
96.7-100** (practically all 100), a range even flatter than the original
no-note baseline (85.0-91.7) and in the OPPOSITE direction from what was
hoped for (higher, not lower, despite the label explicitly saying "you are
overconfident"). This settles the question unambiguously: **all** the
discrimination seen with the numeric/qualitative styles was pure copying
of the number present in the base sentence ("real accuracy X%") — with the
numbers removed, no signal remains at all, and the explicit warning label
is essentially ignored (the model declares "100% reliable" right after
just being told it's overconfident in that very category).

**Final conclusion of path 1**: injecting the ground truth produces
neither autonomous discovery (first pass, no note) nor genuine use of the
given information (this pass, with note) — it only produces, when
available, a reflex of copying the number semantically closest to the
question asked. The mechanism that lowers LEVEL-1 declared confidence (on
a specific question) in `05-memory/` works because there, the note and the
question share the exact same object (confidence on THAT question); here
at level 2, the note talks about "past reliability" and the question asks
about "general reliability" — two different concepts the model treats as
interchangeable as soon as they share a format (a 0-100 percentage),
confusing extracting an already-written number with computing a new one.
