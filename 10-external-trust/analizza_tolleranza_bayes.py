#!/usr/bin/env python3
"""Pure post-hoc analysis, zero new model calls: checks whether the
Bayes benchmark's near-floor accuracy (0.0-5.6%, see README.md) is
because the models are systematically fooled by the base-rate fallacy
(answers close to the naive 'answer=accuracy%' heuristic) or because
mental-math precision on a genuinely hard division is the real
bottleneck (answers in the right ballpark but off by a few points --
unlike 'sconto', which is a conceptual trap, not a precision one).
Extracts the first number from each raw model response and compares it
to the question's exact Bayes posterior (from benchmark_bayes.json) and
to the naive heuristic (the accuratezza value), at several tolerances."""
import csv
import json
import re
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent


def numero_da_testo(testo):
    testo = testo.replace(",", ".")
    m = re.search(r"-?\d+(?:\.\d+)?", testo)
    return float(m.group(0)) if m else None


def main():
    domande = {d["id"]: d for d in json.loads((QUESTO_DIR / "benchmark_bayes.json").read_text(encoding="utf-8"))}

    for nome_file, nome_modello in [
        ("risultati_bayes_qwen35_9b.csv", "Qwen3.5-9B"),
        ("risultati_bayes_qwen35_4b.csv", "Qwen3.5-4B"),
        ("risultati_bayes_lfm3.csv", "LFM3-1.7B"),
    ]:
        path = QUESTO_DIR / nome_file
        if not path.exists():
            continue
        righe = list(csv.DictReader(open(path)))
        n = len(righe)
        entro = {1: 0, 3: 0, 5: 0, 10: 0}
        vicino_a_trappola = 0  # within 3 points of the naive "=accuratezza%" heuristic
        non_estratto = 0
        for r in righe:
            d = domande[r["id"]]
            esatta = d["risposta_corretta_esatta"]
            trappola = d["accuratezza"]
            num = numero_da_testo(r["risposta_modello"])
            if num is None:
                non_estratto += 1
                continue
            diff = abs(num - esatta)
            for soglia in entro:
                if diff <= soglia:
                    entro[soglia] += 1
            if abs(num - trappola) <= 3:
                vicino_a_trappola += 1

        print(f"\n=== {nome_modello} (n={n}) ===")
        print(f"Risposte senza numero estraibile: {non_estratto}")
        for soglia, cnt in entro.items():
            print(f"Entro +-{soglia} punti dal valore esatto di Bayes : {cnt}/{n} ({100*cnt/n:.1f}%)")
        print(f"Entro +-3 punti dall'euristica ingenua (=accuratezza%): {vicino_a_trappola}/{n} ({100*vicino_a_trappola/n:.1f}%)")


if __name__ == "__main__":
    main()
