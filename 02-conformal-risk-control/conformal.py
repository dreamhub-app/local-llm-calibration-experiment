#!/usr/bin/env python3
"""Option 2 - conformal risk control (distribution-free).

Instead of estimating "how much the model trusts itself" (option 1),
here a THRESHOLD is built on the confidence signal with a formal
statistical guarantee: "among accepted answers (confidence >=
threshold), the real error rate is at most alpha, with probability at
least 1-delta" — computed on a calibration set kept separate from the
test set (no model training, it's pure statistics over answers already
produced).

Method: for each candidate threshold, computes the exact upper bound
(Clopper-Pearson) on the error rate among accepted calibration points;
picks the most permissive threshold for which that upper bound, made
monotonic, stays below alpha. Repeats over many random calibration/test
splits (the sample is small, 60 questions per model: a single split
would be misleading) to see how well the guarantee really holds.

Reads the CSVs from ../00-data-collection/risultati_<etichetta>.csv —
never modifies them.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.special import betaincinv

CARTELLA_DATI = Path(__file__).resolve().parent.parent / "00-data-collection"


def carica(etichetta, campo_punteggio):
    path = CARTELLA_DATI / f"risultati_{etichetta}.csv"
    with open(path, encoding="utf-8") as f:
        righe = list(csv.DictReader(f))

    punteggi, y = [], []
    for r in righe:
        try:
            corretto = float(r["corretto"])
            if campo_punteggio == "entropia":
                e = float(r["entropia"])
                p = max(0.0, min(1.0, math.exp(-e)))  # entropy -> pseudo-confidence 0-1
            else:
                p = float(r[campo_punteggio])
        except (ValueError, KeyError):
            continue
        punteggi.append(p)
        y.append(corretto)
    return np.array(punteggi), np.array(y)


def clopper_pearson_upper(sbagliati, n, delta):
    """Exact (1-delta) upper bound on the error rate, over n
    observations with `sbagliati` errors. No asymptotic approximation."""
    if n == 0:
        return 1.0  # no observations: no guarantee possible
    if sbagliati == n:
        return 1.0
    return float(betaincinv(sbagliati + 1, n - sbagliati, 1 - delta))


def scegli_soglia(punteggio_cal, y_cal, alpha, delta):
    """The most permissive (lowest) threshold for which the risk among
    accepted points, in the statistically worst plausible case, stays
    <= alpha.

    Corrected with Bonferroni over the number of candidate thresholds:
    m different thresholds are being tested on the same calibration
    data, so without this correction the 1-delta guarantee would hold
    for ONE threshold chosen in advance, not for "the best one found
    by searching" — with the correction it holds simultaneously for
    every threshold in the grid, whichever one is then selected."""
    candidati = np.unique(punteggio_cal)
    delta_corretto = delta / len(candidati)
    for lam in candidati:  # from the most permissive (accepts everyone) to the strictest
        accettati = punteggio_cal >= lam
        n_acc = int(accettati.sum())
        sbagliati = n_acc - int(y_cal[accettati].sum())
        upper = clopper_pearson_upper(sbagliati, n_acc, delta_corretto)
        if upper <= alpha:
            return float(lam)
    return None  # no threshold reaches the required guarantee on this calibration set


def valuta_alpha(punteggio, y, alpha, delta, ripetizioni, seed):
    rng = np.random.default_rng(seed)
    n = len(y)
    soglie, coperture, errori_reali, violazioni, nessuna_soglia = [], [], [], 0, 0

    for _ in range(ripetizioni):
        idx = rng.permutation(n)
        meta = n // 2
        cal_idx, test_idx = idx[:meta], idx[meta:]
        lam = scegli_soglia(punteggio[cal_idx], y[cal_idx], alpha, delta)
        if lam is None:
            nessuna_soglia += 1
            continue
        accettati_test = punteggio[test_idx] >= lam
        n_acc = int(accettati_test.sum())
        copertura = n_acc / len(test_idx)
        if n_acc == 0:
            errore_reale = 0.0
        else:
            errore_reale = 1 - y[test_idx][accettati_test].mean()
        soglie.append(lam)
        coperture.append(copertura)
        errori_reali.append(errore_reale)
        if errore_reale > alpha:
            violazioni += 1

    return {
        "soglia_media": float(np.mean(soglie)) if soglie else None,
        "copertura_media": float(np.mean(coperture)) if coperture else None,
        "errore_reale_medio": float(np.mean(errori_reali)) if errori_reali else None,
        "violazioni_pct": 100 * violazioni / ripetizioni,
        "nessuna_soglia_pct": 100 * nessuna_soglia / ripetizioni,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--campo", default="entropia",
                     choices=["entropia", "self_consistency", "confidenza_dichiarata"],
                     help="Which signal to use as the confidence score (default: entropia)")
    ap.add_argument("--delta", type=float, default=0.1, help="1-delta is the guarantee's statistical confidence")
    ap.add_argument("--ripetizioni", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    for etichetta in ("lfm3", "qwen35"):
        punteggio, y = carica(etichetta, args.campo)
        print(f"\n{'=' * 72}\n{etichetta.upper()}  —  signal: {args.campo}  "
              f"(n={len(y)}, {100*(1-args.delta):.0f}% guarantee)\n{'=' * 72}")
        print(f"{'alpha (max tolerated error)':<30}{'average coverage':<18}"
              f"{'average real error':<20}{'violations out of ' + str(args.ripetizioni) + ' splits'}")
        for alpha in (0.05, 0.10, 0.20, 0.30):
            r = valuta_alpha(punteggio, y, alpha, args.delta, args.ripetizioni, args.seed)
            copertura = f"{r['copertura_media']*100:5.1f}%" if r["copertura_media"] is not None else "n/a"
            errore = f"{r['errore_reale_medio']*100:5.1f}%" if r["errore_reale_medio"] is not None else "n/a"
            nota = f"  ({r['nessuna_soglia_pct']:.1f}% splits with no valid threshold)" if r["nessuna_soglia_pct"] > 0 else ""
            print(f"{alpha:<30.2f}{copertura:<18}{errore:<20}{r['violazioni_pct']:.1f}%{nota}")


if __name__ == "__main__":
    main()
