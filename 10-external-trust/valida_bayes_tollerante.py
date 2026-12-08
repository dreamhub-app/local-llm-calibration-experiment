#!/usr/bin/env python3
"""Pure post-hoc follow-up to analizza_tolleranza_bayes.py, zero new
model calls: that script showed the Bayes benchmark's near-floor
accuracy (0.0-5.6% at +-1 point) opens up real mixed variance at a
wider tolerance -- Qwen3.5-9B reaches 27.8% within +-10 points, and
critically, it's NOT because the models cluster near the naive
'=accuratezza%' heuristic (only 2.8% of Qwen3.5-9B's answers are near
that trap) -- they're doing a genuine but numerically imprecise
Bayesian correction. This re-scores 'corretto' with a +-10 point
tolerance (loose enough to capture "got the right idea, imprecise
arithmetic" without being so loose it stops meaning anything) and
re-runs the same frozen-gamma trust-score validation as valida_bayes.py
on this relaxed ground truth -- the mixed-variance version of the trap
the margin-independence test actually needs (see README.md's "honest
complication")."""
import csv
import json
import re
import sys
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR))
from valida_trust_score import stats_leave_one_out, brier, pearson, spearman  # noqa: E402
from trust_score import confidenza_esterna, trust_score  # noqa: E402

GAMMA = 0.3
TOLLERANZA = 10


def numero_da_testo(testo):
    testo = testo.replace(",", ".")
    m = re.search(r"-?\d+(?:\.\d+)?", testo)
    return float(m.group(0)) if m else None


def carica_tollerante(csv_path, domande, tolleranza):
    righe = list(csv.DictReader(open(csv_path)))
    out = []
    for r in righe:
        d = domande[r["id"]]
        num = numero_da_testo(r["risposta_modello"])
        corretto = int(num is not None and abs(num - d["risposta_corretta_esatta"]) <= tolleranza)
        out.append({
            "id": r["id"],
            "categoria": r["categoria"],
            "corretto": corretto,
            "confidenza": float(r["confidenza_dichiarata"]),
            "margine": float(r["self_consistency"]),
        })
    return out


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
        righe = carica_tollerante(path, domande, TOLLERANZA)
        loo = stats_leave_one_out(righe)
        corretti = [r["corretto"] for r in righe]
        dichiarata = [r["confidenza"] for r in righe]
        stime, ts, err = [], [], []
        for r in righe:
            acc_loo, marg_loo = loo[r["id"]]
            ce = confidenza_esterna(acc_loo, r["margine"], marg_loo, GAMMA)
            stime.append(ce)
            t = trust_score(r["confidenza"], ce)
            ts.append(t)
            err.append(abs(r["confidenza"] - 100 * r["corretto"]))

        print(f"\n=== {nome_modello} (n={len(righe)}, tolleranza=+-{TOLLERANZA} punti) ===")
        print(f"Accuratezza 'tollerante'                         : {100 * sum(corretti) / len(corretti):.1f}%")
        print(f"Brier declared confidence                        : {brier(dichiarata, corretti):.3f}")
        print(f"Brier confidenza_esterna (history+margin, LOO)   : {brier(stime, corretti):.3f}")
        print(f"Pearson(trust_score, per-question real error)   : {pearson(ts, err):+.2f}")
        print(f"Spearman(trust_score, per-question real error)  : {spearman(ts, err):+.2f}")


if __name__ == "__main__":
    main()
