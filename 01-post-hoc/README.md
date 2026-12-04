# Option 1 — correct without touching the model

Starts from the data already collected in `../00-data-collection/` (doesn't modify it).

- `analizza.py` — the base report: Brier score and calibration table for each of the three raw signals (declared confidence, entropy, self-consistency), per model.
- `ricalibrazione_e_composito.py` — the two real techniques, evaluated with 5-fold cross-validation (so the reported Brier score is honest, not optimistic, despite the small sample):
  1. **Recalibration (Platt scaling)**: straightens out declared confidence alone with a 1D logistic regression.
  2. **Composite signal**: combines the three signatures with a 3-variable logistic regression.

## Result (run of 2026-11-30 on 60 questions, later confirmed on 240)

| Model | Declared confidence, raw | Recalibrated | Composite (3 signals) |
|---|---|---|---|
| LFM3-1.7B (60 questions) | Brier 0.261 | Brier 0.204 (+22%) | **Brier 0.201 (+23%)** |
| Qwen3.5-9B (60 questions) | Brier 0.050 | Brier 0.050 (+0%) | **Brier 0.035 (+31%)** |
| LFM3-1.7B (240 questions) | Brier 0.262 | Brier 0.198 (+25%) | **Brier 0.179 (+32%)** |
| Qwen3.5-9B (240 questions) | Brier 0.068 | Brier 0.063 (+8%) | **Brier 0.041 (+41%)** |

**Recalibration alone has a structural limit**: it can only correct a wrong *level* (shifts the scale), it cannot create discrimination where the original signal has none. On Qwen3.5 declared confidence is nearly constant (100% on almost every question): recalibrating it shifts that level to the right average value, but it stays weak at telling risky questions apart from safe ones.

**The composite signal works well instead**, on both models, because it leans on entropy and self-consistency (weights far larger than declared confidence's in every fit — in fact, in the 240-question run, declared confidence's weight becomes **negative** on both models: the composite model learned that this signal, alone, is more noise than information). With 240 questions the composite shows a clean, monotonic progression: on LFM3, real accuracy rises 0% (20-39% bucket) → 68.2% → 74.6% → 78.9% (80-99% bucket); on Qwen3.5 from 25% → 25% → 64.3% → 97.7%. The composite signal genuinely tells risky questions apart from safe ones — declared confidence alone doesn't.

## Ideas not yet implemented (low benefit/effort ratio with 60 questions per model)

- "Semantic" self-consistency: group answers that are equivalent in meaning instead of exact string match (would need another model call as a judge, or an embedding).
- Widen the benchmark (more than 60 questions) to reduce statistical noise, especially in buckets with few examples.
