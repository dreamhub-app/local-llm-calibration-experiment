# Teaching a local LLM to doubt itself, without retraining it

**A hobbyist research log on calibration and metacognition in small quantized LLMs, run entirely on a single consumer GPU.**

## Abstract

A model's own stated confidence ("I'm 95% sure") is usually a poor predictor of whether it is actually right. This project asks: on small, locally-run, quantized LLMs, with no access to a training stack, can a model be given something closer to *metacognition* — knowing when it's probably wrong — using only architecture around the frozen weights (prompting, resampling, external verification, persistent memory, selective abstention), never fine-tuning?

Across eleven experiment folders, three mechanisms produced real, validated improvements: a persistent per-category calibration memory (Brier score 0.262→0.208 on the weak model), external verification of a model's self-reported reasoning procedure (final-step accuracy 73.3%→83.3%, and up to 100% on a harder benchmark), and an externally-computed trust score that beats the model's own declared confidence at predicting correctness (Brier 0.262→0.191 and 0.068→0.051) without ever asking the model to introspect. Four direct attempts at the hardest goal — getting a model to accurately judge the reliability of its *own* confidence judgments ("meta-meta" awareness) — all failed, each for a different, well-isolated reason; this is reported in full because the failure modes are informative in their own right. All findings come from benchmarks of 20–240 items on 1.7–9B-parameter models and should be read as suggestive pilot results, not statistically powered conclusions — see Limitations.

## Provenance and disclosure

| | |
|---|---|
| **Research direction, experiment design, interpretation** | Pascal (project owner) |
| **Code authoring, test execution, data analysis** | Claude Code (Sonnet 5), acting as an agent under the human director's direction |
| **Inference engine** | `llama.cpp` / `llama-server`, GGUF Q8_0 quantization |
| **Hardware** | Single consumer GPU, AMD RX 9060 XT (16GB VRAM), Vulkan/RADV backend |
| **Models under test** | LFM3-1.7B, Qwen3.5-4B, Qwen3.5-9B, DeepSeek-R1-Distill-Qwen-7B |

All experiment code, prompts, benchmarks, and raw results are in this repository. Every design decision, go/no-go call, and interpretation in this report was made by the human director; the AI agent wrote and ran the code and drafted the analysis under that direction. This disclosure is included because it materially affects how the work should be read — see Limitations for what that implies about independent verification.

## 1. Motivation and constraints

Most work on LLM calibration assumes access to logits, fine-tuning, or large-scale evaluation infrastructure. This project deliberately works without any of that: no training stack is available on this machine (see §3.4), so every mechanism tested has to work by changing what happens *around* a frozen, quantized, consumer-hardware model — what it's asked, how many times, what it's told about its own past performance, and what independent checks are run on its output. The guiding question, reframed partway through the project (see §4), shifted from "can we recalibrate this model's confidence number" to "can we give it, or an orchestrator around it, something that functions like metacognition — without retraining."

## 2. Methodology

A few conventions are shared across nearly every experiment and are stated once here rather than repeated per section.

- **Brier score** is the primary scalar metric for calibration quality throughout: mean squared error between a stated probability (0–1) and the binary outcome (correct/incorrect). Lower is better; 0 is perfect, 0.25 is what "always declare 50%" gets you on a balanced task.
- **Self-consistency / resampling**: the same prompt is sampled *n* times (typically 5) at non-zero temperature; the fraction of samples agreeing with the majority answer ("margin") is used as a behavioral confidence signal, independent of whatever confidence the model states in words.
- **Leave-one-out (LOO) validation**: whenever a per-category historical statistic is used to evaluate a specific question, the question being evaluated is excluded from the statistic that evaluates it, to avoid the circularity of a data point predicting itself.
- **Out-of-sample parameter tuning**: free parameters are fit on one model only and then frozen and applied unchanged to a second model, as a (lightweight) generalization check rather than a same-data validation.
- **External verification, never `eval()`**: wherever a model's output is checked against an independent computation (an arithmetic expression, a logical chain), the check is done with a restricted AST-based parser that only evaluates numbers and operators — the model's output is untrusted text and is never passed to a general-purpose code evaluator.
- **Related concepts** this project builds on without reproducing: Brier score (Brier, 1950); Platt scaling (Platt, 1999); conformal prediction (Vovk et al., 2005); self-consistency decoding (Wang et al., 2022); chain-of-thought reasoning (Wei et al., 2022); selective prediction / reject option classification (Chow, 1970; El-Yaniv & Wiener, 2010).

## 3. Phase 1 — Signal engineering over a frozen model

The project's first four folders (`00`–`03`) ask a narrower question than the rest: not "does the model have metacognition" but "is there *any* usable signal already available, and can it be post-processed into something better calibrated." This phase set the baseline that motivated everything after it.

### 3.1 Benchmark and baseline (`00-data-collection/`)

240 question/answer pairs across 6 categories (Matematica, Geografia, Storia, Scienza, Cultura, Logica), each with a known correct answer, run once per model with declared confidence, token-level entropy, and self-consistency all collected per question.

![Declared confidence vs. real accuracy](report/figures/fig1_baseline_confidence_vs_accuracy.svg)

Declared confidence is close to useless as a signal: LFM3-1.7B is systematically overconfident (declares ~99–100% on categories where it is actually 61–79% correct); Qwen3.5-9B's declared confidence is nearly constant at 99% regardless of topic, so it carries no discriminative information at all even though the model itself is usually correct.

### 3.2 Post-hoc recalibration and a composite signal (`01-post-hoc/`)

Two interventions on the already-collected data, no new model calls: Platt scaling (a 1-parameter logistic recalibration of the declared-confidence curve) and a composite signal (logistic regression over declared confidence, token entropy, and self-consistency).

![Brier score cascade](report/figures/fig2_brier_cascade.svg)

The composite signal outperforms simple recalibration on both models, and in both fitted models declared confidence receives a *negative* regression weight — behavioral signals (entropy, self-consistency) carry the real information; the model's own words work against the fit.

### 3.3 Conformal risk control (`02-conformal-risk-control/`)

A first attempt at a different kind of guarantee: instead of a confidence *estimate*, a formal statistical bound (threshold calibration with Clopper–Pearson / Bonferroni correction) on the error rate within a flagged subset. Works well on Qwen3.5-9B, whose true error rate is low enough that useful thresholds exist; does not yet work on LFM3, whose true error rate (~26%) is too close to the tested alpha levels (0.30) to produce a useful guarantee at this benchmark's size (60 questions/model) — would need a substantially larger benchmark to separate the two.

### 3.4 Fine-tuning (`03-training/`) — suspended

Deliberately not attempted: no training stack (PyTorch+ROCm, or a CPU fallback) was verified on this machine at the time of writing — only an inference engine. This is the reason the rest of the project is scoped to "architecture, not weights" rather than a choice of research philosophy; see Limitations for the honest framing of this constraint.

## 4. Phase 2 — Toward human-like metacognition: an architecture-only roadmap

After phase 1, the project reframed its goal around a four-point roadmap, each point targeting a different component of what, in a person, would be called metacognition — none of it implemented by changing model weights.

### 4.0 Point 0 — Breaking statelessness: persistent calibration memory (`05-memory/`)

A model is stateless between calls by default — it cannot "remember" that it was overconfident on Matematica yesterday. A SQLite store (`memoria.py`) keyed by (model, question_id) accumulates per-category accuracy vs. declared confidence across runs, and a short calibration note (either a qualitative over/under-confidence label, or a note stating a target confidence number) is injected into the confidence-elicitation system prompt.

![Memory intervention, Brier score](report/figures/fig10_memory_intervention.svg)

On LFM3-1.7B: Brier 0.262→0.226 (qualitative note) or →0.208 (numeric note) — approaching the formal Platt-scaling recalibration of §3.2 (0.198) using only a prompt-level mechanism, no regression fit. Real accuracy is unchanged (73.8% in both cases), confirming the note affects only the confidence call, not the deterministic answer. On Qwen3.5-9B the effect is correctly negligible (0.068→0.066): its historical gap is already under threshold in every category, so the mechanism does not force an unwarranted correction where none is needed.

### 4.1 Point 1 — Granular introspection (`06-granular-introspection/`)

Rather than one confidence number for a whole answer, can a model localize *which step* of a multi-step problem it's unsure about? 60 fixed 2-step math/logic problems, with per-step declared confidence and per-step self-consistency collected independently.

Per-step declared confidence failed exactly as declared confidence failed in §3.1: constant ~100% regardless of whether that step was actually right, zero localization power. Per-step self-consistency worked:

![Step-localization precision by model](report/figures/fig11_introspection_localization.svg)

Localization precision was capability-dependent in an informative way: 58% (barely above chance) on the weak model (LFM3, only 37.9% step accuracy to work with), 88% on Qwen3.5-4B (66.7%→78.3% step accuracy — enough real errors to sample, and capable enough for the signal to mean something), and a reported 100% on Qwen3.5-9B — but from only 2 total error cases, too small a sample to trust as an effect size. The general lesson: this kind of signal needs a model in the *middle* of the capability range for the task, not the strongest or weakest available.

### 4.2 Point 2 — A control loop, not just a localizer (`07-control-loop/`)

Knowing *where* a model is uncertain is a different problem from knowing *what's actually right*. First attempt: whenever a step's self-consistency agreement fell below 0.6 ("at risk"), overwrite the greedy answer with the resampled majority vote. Result: accuracy got *worse* (71.7%→66.7%, 60 questions, Qwen3.5-4B). Root cause, found by inspecting every flagged case: every flagged step had agreement ≤0.5 — never a real majority, only a noisy plurality — so "the winner of the vote" was about as likely to break a correct greedy answer as to fix a wrong one.

Fix: escalate to more samples only on questions with at least one flagged step (bounding extra cost to the ~13% flagged minority), and override the greedy answer only when the enlarged sample pool shows a genuine majority (>50%, not just a plurality) — otherwise leave the step flagged but untouched.

| Variant | Accuracy |
|---|---|
| No intervention (greedy) | 71.7% |
| Naive overwrite on any flag (plurality) | 66.7% |
| Escalate + require true majority | 73.3% |

Zero regressions with the majority-only rule (vs. 3–4 with naive overwrite). This "never act on a weak plurality, only on a true majority" rule is reused directly in two later experiments (§4.3, §4.4's abstention design) and is one of the most portable findings in the project.

### 4.3 Point 3 — An external judge that isn't fooled by words (`08-external-feedback/`)

The project's largest and most productive chapter. Core idea: make the model state the arithmetic *expression* behind a step, not just the resulting number, and have an independent Python AST parser re-evaluate that expression — zero extra model calls, since the check is a plain calculation.

Decomposed into four progressive levels on the same task (LFM3, "discount" category) to separate two effects that otherwise get confounded:

![Four-level decomposition](report/figures/fig3_four_level_decomposition.svg)

The largest jump (+36.6 points) comes from merely *asking for the expression*, before any verification — "format forcing": externalizing the procedure measurably raises accuracy by itself. External verification adds another 10 points, reaching 83.3%, with 71.4% precision / 62.5% recall on the "incoherent" flag — it catches only *execution* slips (an arithmetic mistake), not *setup* errors (the wrong formula chosen in the first place; 3 such cases stayed invisible, as expected by construction).

Combining this with the majority-vote mechanism of §4.2 produced a **null result** (83.3%→83.3%, 155 extra calls for nothing): the remaining errors are all the same systematic conceptual confusion, repeated with high sample agreement — a systematic, confident error, which majority voting cannot in principle catch, because by definition the samples agree with each other (and with the error).

**Extension to harder arithmetic.** Raising the difficulty (3×2-digit multiplication instead of 2×2) finally pushed even the "strong" model, Qwen3.5-9B (otherwise at or near ceiling everywhere in this project), below 60% before verification:

![Harder task, before/after verification](report/figures/fig4_level4_before_after.svg)

External verification brought every model back to near-100%, with the best precision/recall of the project (100%/100% on every step, every model). A new residual failure mode appeared here for the first time: the *declared expression itself* can be corrupted (an operator missing, or an already-wrong intermediate value propagated from a prior step) — Python correctly flags the inconsistency but "corrects" toward a different wrong number, since it can only check the arithmetic, not infer intent. Two targeted fixes (propagate the Python-corrected value between steps; an anchor that recognizes when the model skipped an entire operation and substitutes the right raw quantity when exactly one unambiguous candidate exists) closed all but one of the resulting cases — the one left open involves a genuine ambiguity between two equally plausible candidate values, and was deliberately left unresolved rather than guessed.

**The hunt for a *noisy* (not systematic) residual.** A systematic, confident error (model always wrong the same way, high sample agreement) cannot by construction be fixed by majority voting. Is there an *analogous but noisy* error — where samples genuinely disagree — on which voting could work? Three attempts failed (scaling up the numbers in the same trap; a different conceptual trap on profit margin, which turned out not to be a wrong heuristic for this model at all); a fourth succeeded: resampling the same problem with a model that reasons natively in free text before answering (DeepSeek-R1-Distill-Qwen-7B), at temperature 0.6, instead of completing a single-turn JSON response.

![Resolving ambiguous cases with native reasoning](report/figures/fig5_deepseek_noisy_residual.svg)

21 of 30 previously-"always wrong" questions showed genuine sample disagreement under native reasoning — something never observed with single-turn JSON completion, even at non-zero temperature. 92.5% of the wrong samples were the exact same conceptual confusion already seen in LFM3, just unstable instead of fixed. Applying the majority-only rule from §4.2: 19/30 resolved correctly, 6/30 correctly left as a tie (no action), and 5/30 remained systematic even here — no mechanism tested in this project is a universal guarantee.

Two generalization checks clarified *why* this combination specifically worked: DeepSeek on the profit-margin trap (no error at all — it has no wrong heuristic to fall into there) and Qwen3.5-4B with native reasoning enabled on the discount trap (also no error — simply too capable once genuinely reasoning). The effect needs the **intersection** of two factors: a wrong heuristic of intermediate strength (not absent, not iron-clad) *and* a generation mechanism that can actually diverge between samples (sampled chain-of-thought, not single-turn completion, regardless of temperature).

### 4.4 Point 4 — The limits of a model's own metacognition (`09-meta-meta/`)

The most ambitious goal attempted, and the one with the most direct negative results: not "does the model know it's bad at math" but "does the model know *how much to trust its own confidence judgment* about being bad at math." Four distinct attempts, each failing for a different, well-isolated reason.

**Attempt 1 — ask directly.** Self-rated reliability of own stated confidence, per topic, compared against the real calibration gap from §3.1: no real discrimination. LFM3 stays in a narrow 85.0–91.7 band regardless of a real gap ranging 20–38 points; Qwen3.5-9B gives literally the same number (95) for all 6 categories, zero variance.

**Attempt 2 — tell it directly.** If the model won't discover its own calibration gap, will it *use* it if told explicitly (reusing §4.0's memory note, now with an explicit target number)? Self-ratings appeared to finally discriminate between categories — until a control run using a note with the *same* label for every category produced the *exact same numbers*: the model was mechanically copying a number already written in the note, not judging anything. Stripping all numbers from the note collapsed self-ratings back to a near-100% constant, ignoring even an explicit "you are overconfident" warning.

**Attempt 3 — force a choice, don't ask for a score.** Perhaps an absolute 0–100 scale compresses real but small differences. Forced pairwise choice between all 15 topic pairs ("which of these two do you trust your stated confidence on more?") — after discovering and correcting a strong position bias (the model picks whichever topic is listed first 85% of the time on LFM3, 62% on Qwen3.5-9B; corrected by balancing presentation order):

![Forced-choice win rate vs. real calibration gap](report/figures/fig6_forced_choice_scatter.svg)

On LFM3, a strong, correctly-signed correlation (Pearson −0.76): the topic with the worst real calibration gap ("Cultura") loses essentially every comparison, regardless of position — a genuine signal, though it only captures the single most extreme topic, not a full ranking. On Qwen3.5-9B, a correlation of similar strength but **inverted** (+0.75): it prefers the very topics (Matematica, Logica) where it is *slightly* less well calibrated — plausibly a trained-in stereotype ("technical subjects seem more reliable") pointing the wrong way relative to the measured reality.

**Attempt 4 — let it actually think.** The only mechanism that broke a "flat" pattern in §4.3 was sampled native reasoning. Same question as Attempt 1, posed to DeepSeek-R1. Result: pure noise, not signal — within-topic variance across 3 samples of the same question was nearly double the between-topic variance. Unlike §4.3's noisy residual, there is no concrete procedure here for sampling to oscillate around: the question asks for an abstract judgment about an entire topic, with nothing to anchor to, and sampling just produces noise around an arbitrary number.

Four ways in, four distinct failure modes, now well mapped: no discrimination / mechanical copying of an already-written number / a partial (LFM3) or inverted (Qwen3.5-9B) signal / pure unanchored noise. Point 4 in its most direct, prompt-based form remains open.

### 4.5 Point 4, a different path — an externally-computed trust score (`10-external-trust/`)

After four failed attempts at asking the model to introspect, a different hypothesis: perhaps the problem isn't that this kind of metacognition is impossible, but that asking for it *in words* is the wrong mechanism. An external orchestrator — plain code, never the model — can compute a trust score using only signals already validated elsewhere in this project: per-category historical accuracy (§4.0) and resampling agreement margin (§4.2). The model is never asked about its own reliability.

Two distinct quantities: **`external_confidence`** reconstructs "how trustworthy is this answer" without ever reading the model's stated confidence — it plays the same role as declared confidence and is evaluated the same way (Brier score). **`trust_score`** is how much the model's *declared* confidence agrees with that reconstruction — this is what answers §4.4's original question, without ever interrogating the model about itself.

The free parameter of the reconstruction formula (`gamma`) was fit on LFM3 data only, then frozen and applied unchanged to Qwen3.5-9B — a genuine out-of-sample test, not a same-data validation.

![Brier score: declared vs. externally-reconstructed confidence](report/figures/fig7_trust_score_brier.svg)

On both models, a reconstruction built only from category history and resampling margin is closer to ground truth than the model's own stated confidence — approaching the composite signal of §3.2 (which, unlike this mechanism, *does* use declared confidence as an input feature).

**A striking number, checked and downsized.** The correlation between mean trust-score and the real per-category calibration gap looked almost perfect (−1.00 LFM3, −0.98 Qwen3.5-9B) — tempting to read as resolving §4.4's sign inversion in one stroke. Row-by-row inspection showed this is largely an artifact: declared confidence is nearly flat per category (98.9–100%) on both models, which mechanically inflates a category-level correlation. Disaggregating to the question level, the signal is real and well-behaved *specifically where there are real errors to diagnose* (Matematica/Logica on Qwen3.5-9B, Pearson down to −0.75); in near-ceiling categories (e.g. Storia, 100% correct) a single off-pattern row explains nearly the whole correlation. On LFM3 the signal stays weak everywhere, not masked by any averaging. (A secondary, left-as-documented limitation: the hand-rolled Spearman implementation used throughout this project does not average tied ranks, which is unreliable under the heavy ties typical of high-accuracy categories — left unfixed to preserve comparability with already-published numbers, not silently patched.)

**Wired to live memory, tested end-to-end.** Everything above uses static historical CSVs. The version intended for real use reads history directly from the SQLite store that §4.0's memory mechanism updates on every new response. A genuine (not simulated) end-to-end run: a brand-new question never seen before ("what is 34×28?") posed to LFM3, live. The model declared 100% confidence — its usual pattern — but resampling showed low agreement (it explored a wrong path before converging on the right answer). The system correctly flagged that stated confidence as poorly supported by the evidence, even though the final answer was in fact correct: the trust score measures whether confidence is *justified*, not whether the answer is right. The response was then written back into the memory store, available to the next estimate.

**Does the self-updating history converge over time?** Twenty new, never-seen questions, run sequentially on a single server session, each response registered immediately so the next question sees updated history.

![Running historical accuracy estimate over 20 sequential questions](report/figures/fig8_convergence.svg)

The running estimate stayed within a 5.6-point band (61.8–67.4%), inside the theoretical binomial noise expected at this sample size (±7.4 points at n=41, narrowing to ±6.1 at n=61) — no drift, though 20 questions are too few to rigorously demonstrate convergence rather than simply "no observed drift."

**Turning observation into action.** Everything above only *observes*. First attempt at an intervention: when trust score is low, overwrite the answer with the resampling majority — the same mechanism as §4.2. Result: it fires **zero times out of twenty**. Not a bug — a structural finding: resampling margin feeds *both* the trust-score formula *and* the "true majority" gate required to act, so low trust (often itself caused by low margin) and an actionable majority are nearly mutually exclusive by construction on this data. This was caught by an explicit consistency check in the code, not assumed.

Alternative chosen instead — one that doesn't require a majority: **abstain**. Flag an answer "needs review" instead of silently returning it, when trust score falls below a threshold (selective prediction).

![Selective abstention: accuracy with/without intervention](report/figures/fig9_selective_abstention.svg)

Answering only the 70% of questions accepted (14/20), accuracy on that subset rises from 60.0% to 64.3%. Of the 6 abstained questions, 3 were genuinely wrong (useful catch) and 3 were actually correct (false alarm, an opportunity cost) — a real but modest effect, and the first point in the entire project where an externally-computed signal changes behavior rather than merely observing it.

## 5. Limitations

- **Small samples throughout.** Benchmarks run 20–240 items, with 3–6 resamples per condition. Several effects are explicitly flagged, in the experiment logs themselves, as "not a stable effect size" — measured on one or two runs, not repeated across random seeds.
- **Narrow, synthetic benchmarks.** The conceptual "traps" (discount vs. savings, profit margin, weekday chains, logical implication chains) are generated by deterministic templates written for this project. The risk of having built intuitions that fit these specific generators rather than open-ended real tasks is real and untested.
- **Correlations on very few points.** The §4.4 coefficients (−0.76 / +0.75) and the §4.5 category correlations are computed on 6 and up to 8 categories respectively. They are suggestive, not statistically rigorous — no confidence intervals, no significance testing, and the §4.5 figures were specifically checked and found to be partly an artifact of near-constant declared confidence (see §4.5).
- **Verification is domain-bound.** The §4.3 mechanism works because an arithmetic expression is independently recomputable. For domains without an objective "calculator" (history, culture, open-ended judgment), this approach simply does not apply, and nothing equivalent has yet been tried there.
- **Some fixes exploit the benchmark generator, not the underlying problem.** Two of the Logica fixes in §4.3 rely explicitly on an invariant of the specific template used to generate questions. If the generator changed, these fixes would need revisiting — documented as such, not as general solutions.
- **"Architecture, not weights" only half-tested.** Point 4 (§4.4, §4.5) was explored entirely through prompt and orchestration variants. No genuine architectural change (a structured memory of a different kind, a mechanism purpose-built for metacognition) has been tried — an honest shortfall against the project's own stated premise, itself a consequence of the training-stack constraint in §3.4.
- **Small, quantized models on one consumer GPU.** All results are on 1.7–9B-parameter quantized models on a single consumer GPU. There is no guarantee the same dynamics (overconfidence patterns, position bias, mechanical copying) hold at larger scale or on different hardware/serving stacks.
- **No naive baselines in most sections.** Outside §3.1 and §3.2, later experiments don't always compare against a naive baseline (e.g. "always declare 70%", or a randomly chosen intervention), making it harder to attribute the full observed gain to the specific mechanism proposed rather than to format effects alone.
- **The trust-score intervention (§4.5) is measured on very little data.** The convergence run and the abstention result are a single run of 20 questions, one category, one model, with a threshold (60) chosen without a separate tuning pass. The effect (60.0%→64.3%) is real but needs repetition before it should be trusted as an effect size.
- **Authorship and independent verification.** As disclosed above, all code was authored and executed by an AI agent (Claude Code, Sonnet 5) under human direction, not run independently by a third party. The repository is structured so every number here is reproducible from the included code and raw data (see §7); readers who want independent confirmation should re-run the scripts rather than take the narrative at face value.

## 6. Reusable patterns and potential applications

- **External verification of a stated procedure** (§4.3): ask for the explicit procedure, verify it with an independent tool, propagate the corrected value forward. Generalizes to anywhere output decomposes into objectively checkable steps — the closest real-world analogue is code generation verified by automated tests.
- **"True majority, not plurality"** (§4.2): a simple, reusable safety rule for any multi-sample voting system — never overwrite a single answer on a weak plurality, only on agreement that genuinely exceeds 50%.
- **Per-category calibration memory** (§4.0): a long-running assistant answering recurring categories of questions can use the same lightweight external diary — no training — to make its stated confidence modestly more trustworthy over time.
- **Negative results as a risk map**: knowing that majority voting cannot in principle catch a systematic, confident error tells you exactly when a different tool (external verification) is needed instead of more resampling. Knowing a model can mechanically copy a number instead of reasoning about it is a concrete warning for anyone building similar self-assessment prompts.
- **Abstaining instead of answering** (§4.5): a general selective-prediction pattern, reusable in any system where answering wrong silently costs more than flagging "not sure, please verify."
- **A replicable case study**: the entire project ran on consumer hardware with free, open-source tooling, with every experiment (including failed ones) documented traceably — a concrete starting point for anyone exploring the same question without dedicated training infrastructure.

## 7. Reproducibility

Every experiment folder (`00-data-collection/` through `10-external-trust/`) contains its own `README.md` with the exact commands used to reproduce its results, the raw CSV/JSON data collected, and the analysis scripts that produced every number in this report (nothing here was hand-copied from a run that isn't saved in the repo). Static figures in `report/figures/` are generated from `report/make_figures.py`, a dependency-free Python script — the numbers inside it are copied from the experiment logs, not recomputed, so it is a renderer, not an analysis step. Running any experiment requires `llama-server` (or an equivalent OpenAI-compatible local inference server) and the model weights listed in the Provenance table; none of the models used are proprietary or gated.

## 8. Future work

- Resolve the margin-sharing structural conflict found in §4.5 by drawing independent resampling sets for the trust-score computation and for any action-gate built on top of it.
- Repeat the §4.5 convergence and abstention experiments at larger scale and on a second model (only LFM3 has been tested end-to-end so far).
- Align question IDs between `08-external-feedback/` and `10-external-trust/` so the verification-flag signal (§4.3) can become a third input to the trust score, alongside history and resampling margin.
- Try a genuine architectural change for point 4 (§4.4) instead of another prompt variant — e.g., a structured memory purpose-built for tracking *meta*-level reliability, not just per-category accuracy.
- If a training stack ever becomes available on this hardware, revisit §3.4 directly rather than only working around its absence.

---
*Report content, figures, and data in this repository are released under CC BY 4.0. Code is released under the MIT License (see `LICENSE`). Written by Claude Code (Sonnet 5) under the direction of the repository owner; see Provenance above.*
