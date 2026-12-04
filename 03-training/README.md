# Option 3 — training (suspended)

Suspended due to hardware limits: this needs a *training* stack, not just an inference one. `llama.cpp` (used in `00-data-collection/`) only does inference. Fine-tuning would need PyTorch, ideally with ROCm support for this machine's AMD GPU (not verified/installed), or CPU training — much slower.

## Why it would help, in theory

A model's stated confidence has never been the direct target of any standard training stage (neither pre-training nor the RLHF that follows it) — in fact it's documented that RLHF tends to make calibration *worse* than the pre-RLHF model, because "sounding confident and helpful" gets rewarded, not honesty about uncertainty. Fixing this at the root would need:
- fine-tuning (even lightweight, LoRA) on data like what's collected in `00-data-collection/` (question, answer, a target confidence computed from the real correctness rate), or
- an RLHF/DPO-style reward that directly penalizes the Brier score of the declared confidence.

## To check if/when this is picked back up

- Whether working ROCm support for PyTorch already exists for this card (not checked at the moment).
- A realistic minimum dataset size for a LoRA of this kind (the current benchmark of 60 questions per model is too small).
- How to get from a fine-tuned model back to a `.gguf` usable by `llama-server` (the conversion pipeline exists in llama.cpp, but needs verifying for the chosen model).
