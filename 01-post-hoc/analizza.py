#!/usr/bin/env python3
"""Confronta, per uno o più file di risultati, Brier score e calibrazione
dei tre segnali di "sicurezza": confidenza dichiarata, entropia (convertita
in una pseudo-confidenza), self-consistency."""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path


def carica(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def a_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def aggiungi_confidenza_entropia(righe):
    out = []
    for r in righe:
        r = dict(r)
        e = a_float(r.get("entropia"))
        # entropia = -log(prob media del token scelto); prob media = exp(-entropia)
        r["confidenza_entropia"] = max(0.0, min(100.0, math.exp(-e) * 100)) if e is not None else None
        out.append(r)
    return out


def brier(righe, campo, scala100):
    valori = []
    for r in righe:
        c = a_float(r.get(campo))
        corretto = a_float(r.get("corretto"))
        if c is None or corretto is None:
            continue
        p = c / 100 if scala100 else c
        valori.append((p - corretto) ** 2)
    return (sum(valori) / len(valori)) if valori else None


def tabella_calibrazione(righe, campo, scala100, ampiezza=20):
    bins = defaultdict(lambda: [0, 0])
    for r in righe:
        c = a_float(r.get(campo))
        corretto = a_float(r.get("corretto"))
        if c is None or corretto is None:
            continue
        p = (c / 100 if scala100 else c) * 100
        b = min(100 - ampiezza, int(p // ampiezza) * ampiezza)
        bins[b][0] += 1
        bins[b][1] += corretto
    return [(b, n, corretti / n) for b, (n, corretti) in sorted(bins.items())]


def report(etichetta, righe):
    righe = aggiungi_confidenza_entropia(righe)
    n = len(righe)
    corretti = sum(a_float(r["corretto"]) for r in righe)
    print(f"\n{'=' * 60}\n{etichetta.upper()}  —  {n} domande, {int(corretti)} corrette ({100*corretti/n:.0f}%)\n{'=' * 60}")

    segnali = [
        ("confidenza_dichiarata", True, "Confidenza dichiarata (il modello si descrive)"),
        ("confidenza_entropia", True, "Confidenza da entropia (prob. media del token scelto)"),
        ("self_consistency", False, "Self-consistency (accordo su 5 campionamenti)"),
    ]
    for campo, scala100, titolo in segnali:
        b = brier(righe, campo, scala100)
        if b is None:
            print(f"\n  {titolo}: dati insufficienti")
            continue
        print(f"\n  {titolo}")
        print(f"    Brier score = {b:.3f}  (0 = perfetto, 0.25 = come tirare a indovinare al 50%)")
        for bucket, cnt, acc in tabella_calibrazione(righe, campo, scala100):
            scarto = acc * 100 - (bucket + 10)
            segno = "~" if abs(scarto) <= 10 else ("overconfident" if scarto < 0 else "underconfident")
            print(f"      confidenza {bucket:3d}-{bucket+19}%  (n={cnt:2d})  "
                  f"->  accuratezza reale {acc*100:5.1f}%   [{segno}]")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python3 analizza.py risultati_lfm3.csv risultati_qwen35.csv ...")
        sys.exit(1)
    for path in sys.argv[1:]:
        righe = carica(path)
        etichetta = righe[0]["modello"] if righe else Path(path).stem
        report(etichetta, righe)
