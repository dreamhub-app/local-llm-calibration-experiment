# Local LLM Calibration

**For the full research report covering the whole project (all 11 experiment folders, methodology, limitations, figures): see [`REPORT.md`](REPORT.md).** This `README.md` is a short working index into the folders below.

Give a local model (via `llama-server`, the same engine used in `~/ia/`) a measurable form of "metacognition": knowing when it's likely to be wrong.

## Structure

| Folder | Status | Contents |
|---|---|---|
| `00-data-collection/` | done | The benchmark (60 questions, known answers) and the script that starts one model at a time, collects three uncertainty signals (declared confidence, entropy, self-consistency), and saves them to CSV. Already run on LFM3-1.7B and Qwen3.5-9B. |
| `01-post-hoc/` | done | Correcting the already-collected signals without touching the model: recalibration (Platt scaling) and a composite signal. See its `README.md` for results. |
| `02-conformal-risk-control/` | done (first pass) | Conformal risk control: a formal statistical guarantee instead of a confidence estimate. Works, but shows that with 60 questions per model only wide thresholds (alpha=0.30) can be guaranteed — see its `README.md`. |
| `03-training/` | suspended | Fine-tuning/RLHF targeted at calibration — would need a training stack this machine doesn't currently have. |

## Main result so far

A model's stated confidence is nearly useless as a signal: on the small model (LFM3) it is systematically inflated, on the more capable one (Qwen3.5) it is simply constant (almost always "100%"). A signal the model produces anyway — the entropy of its generated tokens — together with self-consistency across multiple samples, discriminates much better between questions it's about to get wrong. Details and numbers in `01-post-hoc/README.md`.
