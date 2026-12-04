# Option 2 — change the approach (conformal risk control)

Instead of estimating "how much the model trusts itself" (option 1), here we look for a **threshold on the confidence signal with a formal statistical guarantee**: *"among accepted answers (confidence ≥ threshold), the real error rate is at most alpha, with probability ≥ 1-delta"* — calibrated on half the data and checked on the other half, no model training.

`conformal.py` implements the method with an exact upper bound (Clopper-Pearson) on the error rate, corrected with a Bonferroni correction for the number of candidate thresholds tested (otherwise the guarantee would only hold for a threshold chosen in advance, not for the best one found by searching). Repeats over 300 random calibration/verification splits, because with 60 questions per model a single split would be misleading.

## Result with 60 questions per model (initial run)

| alpha (max tolerated error) | LFM3 (real error ≈28%) | Qwen3.5 (real error ≈5%) |
|---|---|---|
| 0.05 / 0.10 | no valid threshold | no valid threshold |
| 0.20 | no valid threshold | coverage 93.4%, real error 4.2% (45% of splits) |
| 0.30 | coverage 50%, real error 46.7% — found in only 0.3% of splits | coverage 96.9%, real error 2.9% (100% of splits) |

## Result after widening the benchmark to 240 questions per model

| alpha (max tolerated error) | LFM3 (real error ≈26%) | Qwen3.5 (real error ≈7%) |
|---|---|---|
| 0.05 | no valid threshold | no valid threshold |
| 0.10 | no valid threshold | **coverage 82.6%, real error 2.6%** (89% of splits) |
| 0.20 | no valid threshold | **coverage 99.0%, real error 5.8%** (100% of splits) |
| 0.30 | coverage 57.2%, real error 24.4% — found in 20.7% of splits (still unreliable) | coverage 99.0%, real error 5.9% (100% of splits) |

**Confirms the hypothesis exactly**: quadrupling the data, a reliable guarantee at `alpha=0.10` appeared on Qwen3.5 that wasn't there before (now succeeds in 89% of splits, real error 2.6% — well under the threshold). On LFM3 there's an improvement too (from 0.3% to 20.7% of splits finding a threshold at alpha=0.30) but it stays too close to the model's real error rate (26%) to be a guarantee worth relying on: this works fine as long as the target `alpha` stays comfortably above the real error rate, which isn't yet the case here.

**Practical conclusion**: the method scales well with more data, exactly as expected. For LFM3, another doubling or tripling of the benchmark would probably be needed to make `alpha=0.20` reliable too.

## To try next

- Redo the same comparison using the composite signal from `../01-post-hoc/` instead of entropy alone (still requires keeping calibration and verification separate from any data used to train the composite).
- Widen `benchmark.json` further to see whether `alpha=0.20` becomes reliable for LFM3 too.
