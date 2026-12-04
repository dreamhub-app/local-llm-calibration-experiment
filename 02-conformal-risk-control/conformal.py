#!/usr/bin/env python3
"""Opzione 2 - conformal risk control (distribution-free).

Invece di stimare "quanto il modello si fida di sé" (opzione 1), qui si
costruisce una SOGLIA sul segnale di confidenza con una garanzia statistica
formale: "tra le risposte accettate (confidenza >= soglia), l'errore reale
è al massimo alpha, con probabilità almeno 1-delta" — calcolata su un set
di calibrazione tenuto separato dal set di verifica (niente addestramento
del modello, è pura statistica sopra le risposte già prodotte).

Metodo: per ogni soglia candidata, calcola il limite superiore esatto
(Clopper-Pearson) sul tasso di errore tra i punti di calibrazione accettati;
sceglie la soglia più permissiva per cui quel limite superiore, reso
monotono, resta sotto alpha. Ripete su molti split casuali calibrazione/
verifica (il campione è piccolo, 60 domande per modello: un solo split
sarebbe fuorviante) per vedere quanto la garanzia regge davvero.

Legge i CSV da ../00-data-collection/risultati_<etichetta>.csv — non li modifica.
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
                p = max(0.0, min(1.0, math.exp(-e)))  # entropia -> pseudo-confidenza 0-1
            else:
                p = float(r[campo_punteggio])
        except (ValueError, KeyError):
            continue
        punteggi.append(p)
        y.append(corretto)
    return np.array(punteggi), np.array(y)


def clopper_pearson_upper(sbagliati, n, delta):
    """Limite superiore esatto (1-delta) sul tasso di errore, su n osservazioni
    con `sbagliati` errori. Nessuna approssimazione asintotica."""
    if n == 0:
        return 1.0  # nessuna osservazione: nessuna garanzia possibile
    if sbagliati == n:
        return 1.0
    return float(betaincinv(sbagliati + 1, n - sbagliati, 1 - delta))


def scegli_soglia(punteggio_cal, y_cal, alpha, delta):
    """La soglia più permissiva (più bassa) per cui il rischio tra i punti
    accettati, nel caso peggiore statisticamente plausibile, resta <= alpha.

    Corretto con Bonferroni sul numero di soglie candidate: si stanno testando
    m soglie diverse sugli stessi dati di calibrazione, quindi senza questa
    correzione la garanzia 1-delta varrebbe per UNA soglia scelta in anticipo,
    non per "la migliore trovata cercando" — con la correzione vale
    simultaneamente per tutte le soglie della griglia, qualunque sia quella
    poi selezionata."""
    candidati = np.unique(punteggio_cal)
    delta_corretto = delta / len(candidati)
    for lam in candidati:  # dal più permissivo (accetta tutti) al più severo
        accettati = punteggio_cal >= lam
        n_acc = int(accettati.sum())
        sbagliati = n_acc - int(y_cal[accettati].sum())
        upper = clopper_pearson_upper(sbagliati, n_acc, delta_corretto)
        if upper <= alpha:
            return float(lam)
    return None  # nessuna soglia raggiunge la garanzia richiesta su questo set di calibrazione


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
                     help="Quale segnale usare come punteggio di confidenza (default: entropia)")
    ap.add_argument("--delta", type=float, default=0.1, help="1-delta è la confidenza statistica della garanzia")
    ap.add_argument("--ripetizioni", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    for etichetta in ("lfm3", "qwen35"):
        punteggio, y = carica(etichetta, args.campo)
        print(f"\n{'=' * 72}\n{etichetta.upper()}  —  segnale: {args.campo}  "
              f"(n={len(y)}, garanzia al {100*(1-args.delta):.0f}%)\n{'=' * 72}")
        print(f"{'alpha (errore max tollerato)':<30}{'copertura media':<18}"
              f"{'errore reale medio':<20}{'violazioni su ' + str(args.ripetizioni) + ' split'}")
        for alpha in (0.05, 0.10, 0.20, 0.30):
            r = valuta_alpha(punteggio, y, alpha, args.delta, args.ripetizioni, args.seed)
            copertura = f"{r['copertura_media']*100:5.1f}%" if r["copertura_media"] is not None else "n/d"
            errore = f"{r['errore_reale_medio']*100:5.1f}%" if r["errore_reale_medio"] is not None else "n/d"
            nota = f"  ({r['nessuna_soglia_pct']:.1f}% split senza soglia valida)" if r["nessuna_soglia_pct"] > 0 else ""
            print(f"{alpha:<30.2f}{copertura:<18}{errore:<20}{r['violazioni_pct']:.1f}%{nota}")


if __name__ == "__main__":
    main()
