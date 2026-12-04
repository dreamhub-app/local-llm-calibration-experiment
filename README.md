# Calibrazione LLM locale

**For an English research report covering the whole project (all 11 experiment folders, methodology, limitations, figures): see [`REPORT.md`](REPORT.md).** This `README.md` is the original Italian working index, kept for local/day-to-day context.

Dare a un modello locale (via `llama-server`, lo stesso motore usato in `~/ia/`) una forma di "metacognizione" misurabile: sapere quando è probabile che stia sbagliando.

## Struttura

| Cartella | Stato | Cosa contiene |
|---|---|---|
| `00-data-collection/` | fatto | Il benchmark (60 domande, risposta nota) e lo script che accende un modello alla volta, raccoglie tre segnali di incertezza (confidenza dichiarata, entropia, self-consistency) e li salva in CSV. Già eseguito su LFM3-1.7B e Qwen3.5-9B. |
| `01-post-hoc/` | fatto | Correggere i segnali già raccolti senza toccare il modello: ricalibrazione (Platt scaling) e segnale composito. Vedi il suo `README.md` per i risultati. |
| `02-conformal-risk-control/` | fatto (primo giro) | Conformal risk control: garanzie statistiche formali invece di una stima di confidenza. Funziona, ma mostra che con 60 domande per modello si riesce a garantire solo soglie larghe (alpha=0,30) — vedi il suo `README.md`. |
| `03-training/` | sospesa | Fine-tuning/RLHF mirato sulla calibrazione — serve uno stack di addestramento che oggi non c'è su questa macchina. |

## Risultato principale finora

La confidenza che un LLM dichiara a parole su di sé è quasi inutile come segnale: nel modello piccolo (LFM3) è sistematicamente gonfiata, in quello più capace (Qwen3.5) è semplicemente costante (sempre "100%"). Un segnale che il modello produce comunque — l'entropia dei token generati — insieme alla self-consistency tra più campionamenti, discrimina molto meglio le domande su cui il modello sta per sbagliare. Dettagli e numeri in `01-post-hoc/README.md`.
