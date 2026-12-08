#!/usr/bin/env python3
"""Validates confidenza_esterna/trust_score (frozen gamma=0.3, same
value already tuned in valida_trust_score.py on the original
00-data-collection benchmark -- not re-tuned here) on the new Bayes
base-rate-fallacy trap (genera_benchmark_bayes.py), the first genuine
conceptual trap found for Qwen3.5-9B after two negative attempts
(bigger numbers on "sconto", the "average speed" harmonic-mean trap --
see README.md). Single category ("Probabilita"), so the leave-one-out
history/margin statistics are computed over the whole benchmark rather
than per-category, reusing valida_trust_score.py's functions
unchanged."""
import sys
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR))
from valida_trust_score import carica, calcola_tutto, brier, pearson, spearman  # noqa: E402

GAMMA = 0.3


def main():
    for nome_file, nome_modello in [
        ("risultati_bayes_qwen35_9b.csv", "Qwen3.5-9B"),
        ("risultati_bayes_qwen35_4b.csv", "Qwen3.5-4B"),
        ("risultati_bayes_lfm3.csv", "LFM3-1.7B"),
    ]:
        path = QUESTO_DIR / nome_file
        if not path.exists():
            print(f"(missing: {nome_file}, skipped)")
            continue
        righe = carica(path)
        dati = calcola_tutto(righe, GAMMA)
        corretti = [d["corretto"] for d in dati]
        brier_dichiarata = brier([d["confidenza"] for d in dati], corretti)
        brier_esterna = brier([d["confidenza_esterna"] for d in dati], corretti)
        ts = [d["trust_score"] for d in dati]
        err = [d["errore_reale"] for d in dati]

        print(f"\n=== {nome_modello} (n={len(dati)}, gamma={GAMMA}) ===")
        print(f"Real accuracy                                   : {100 * sum(corretti) / len(corretti):.1f}%")
        print(f"Declared confidence (min/max/mean)               : "
              f"{min(d['confidenza'] for d in dati):.0f}/{max(d['confidenza'] for d in dati):.0f}/"
              f"{sum(d['confidenza'] for d in dati) / len(dati):.1f}")
        print(f"self_consistency (min/max/mean/stdev)            : "
              f"{min(d['margine'] for d in dati):.2f}/{max(d['margine'] for d in dati):.2f}/"
              f"{sum(d['margine'] for d in dati) / len(dati):.2f}")
        print(f"Brier declared confidence                        : {brier_dichiarata:.3f}")
        print(f"Brier confidenza_esterna (history+margin, LOO)   : {brier_esterna:.3f}")
        print(f"Pearson(trust_score, per-question real error)   : {pearson(ts, err):+.2f}")
        print(f"Spearman(trust_score, per-question real error)  : {spearman(ts, err):+.2f}")


if __name__ == "__main__":
    main()
