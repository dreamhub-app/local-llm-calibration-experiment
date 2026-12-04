<!--
Draft for r/LocalLLaMA. Repo is live: post this as a text post (not a link
post) so the write-up is visible in-feed, with the repo link inline.
Review/edit before posting — this is a draft, not something that has been
posted yet.
-->

# Title options (pick one)

1. I spent a month trying to teach small local LLMs to doubt themselves, without any training — here's what worked and what didn't
2. Calibration & "metacognition" experiments on local quantized LLMs (1.7B-9B), single consumer GPU, full write-up + code
3. Can a local LLM know when it's wrong, without fine-tuning? 11 experiments, honest negative results included

(Suggest #1 or #2 — this sub tends to reward specificity about hardware/models up front, and #3 as a question title can read clickbaity.)

# Body

I've spent the last few weeks running a hobby research project on a single AMD RX 9060 XT (16GB), using `llama-server` and a few quantized models I already had around (LFM3-1.7B, Qwen3.5-4B/9B, DeepSeek-R1-Distill-Qwen-7B). The question: a model's stated confidence ("I'm 95% sure") is usually close to useless for knowing when it's actually wrong — can you fix that *without* retraining anything, just by changing what happens around the frozen model?

Full write-up, all code, raw data and reproduction commands are here: **https://github.com/dreamhub-app/local-llm-calibration-experiment**

A few honest disclosures up front, since this sub cares about this stuff (and so do I): this was built with heavy use of an AI coding agent (Claude Code) under my direction — I designed the experiments and called the shots, it wrote/ran the code and drafted the analysis. The report says so explicitly. I'm not a professional ML researcher; benchmarks here are 20-240 questions, so treat effect sizes as pilot results, not proven numbers — the limitations section is long and not decorative.

**What actually worked:**

- **A persistent per-category calibration memory** (SQLite, updated after every run) — tell the model "historically you're overconfident on math by about 15 points" and its *stated* confidence gets measurably better calibrated (Brier score 0.262→0.208 on the weak model), without touching its actual accuracy at all.
- **External verification of a model's own stated reasoning** — make it declare the arithmetic expression behind a step (not just the number), re-check that expression with a plain Python AST parser (no `eval`, obviously). Zero extra model calls. Took a 73.3% task to 83.3%, and on a harder benchmark took all three models tested (including the "smart" one) from under 60% to ~100%.
- **An externally-computed trust score** — instead of asking the model "how much do you trust yourself" (spoiler: it can't tell you, see below), compute a reconstruction of answer reliability from historical accuracy + resampling agreement, never reading the model's declared confidence at all. It beats declared confidence at predicting correctness, out-of-sample (tuned on one model, frozen, applied unchanged to a second).
- A working abstention mechanism built on that trust score — flag "needs review" instead of answering when trust is low. Small but real: 60.0%→64.3% accuracy on the accepted subset.

**What didn't work, and I think this part is more interesting:**

Four separate attempts to get a model to judge *how reliable its own confidence judgments are* (not "am I right" but "how much should you trust my sense of whether I'm right") all failed — but cleanly, each for a different diagnosable reason: no discrimination at all, mechanically copying a number I'd put in its prompt instead of reasoning about it, a real-but-inverted signal on one model (it trusts itself *more* on topics it's objectively worse at — looks like a trained-in "technical topics feel more reliable" stereotype), and pure noise with no anchor on a reasoning model. I wrote all four up in full because I think the failure modes are more useful to other people than another positive result would be.

Also found, along the way: majority-vote correction over resampled answers can make things *worse* if you act on a weak plurality instead of requiring a true >50% majority (cost me a working afternoon to figure out why a "fix" regressed accuracy); and native chain-of-thought sampling (DeepSeek-R1) can surface genuine disagreement between samples where single-turn JSON completion from a non-reasoning model just repeats the same wrong answer every time, even at temperature 0.6-0.8.

Happy to answer questions about the methodology, the hardware setup, or why I made specific calls — and especially interested if anyone's tried something similar and found different failure modes.
