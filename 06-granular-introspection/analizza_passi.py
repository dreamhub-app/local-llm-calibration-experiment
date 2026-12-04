#!/usr/bin/env python3
"""Compares, on the same questions, three ways to estimate risk on a
2-step problem:
  - "global": a single declared confidence on the whole problem.
  - "per-step declared confidence": one declaration for each of the 2
    steps (already seen, in an earlier run, to be constant at 100% on
    Qwen3.5-4B -- a zero-variance signal, useless by definition).
  - "per-step self-consistency": agreement fraction across 5
    independent samples of the same step, at temperature >0.
For each granular signal, two questions:
  1. Calibration: is the per-step Brier score better than the global
     one?
  2. Localization: when exactly one of two steps is wrong, is the
     signal on THAT step more "at risk" (lower confidence / lower
     agreement) than the one on the right step?
"""
import argparse
import csv


def carica(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def f(riga, campo):
    v = riga.get(campo, "")
    return float(v) if v not in ("", None) else None


def brier(coppie):
    """coppie: list of (signal_0_1, correct_0_1)."""
    if not coppie:
        return None, 0
    errori = [(s - y) ** 2 for s, y in coppie]
    return sum(errori) / len(errori), len(errori)


def corretto_valido(r):
    return r["passo1_corretto"] != "" and r["passo2_corretto"] != ""


def analizza_segnale_per_passo(righe, campo_base, scala, nome):
    print(f"\n=== Signal: {nome} ===")
    coppie_p1, coppie_p2, coppie_tutti = [], [], []
    n_mancanti = 0
    for r in righe:
        s1, s2 = f(r, f"passo1_{campo_base}"), f(r, f"passo2_{campo_base}")
        if s1 is None or s2 is None or not corretto_valido(r):
            n_mancanti += 1
            continue
        s1, s2 = s1 / scala, s2 / scala
        corr1, corr2 = int(r["passo1_corretto"]), int(r["passo2_corretto"])
        coppie_p1.append((s1, corr1))
        coppie_p2.append((s2, corr2))
        coppie_tutti.append((s1, corr1))
        coppie_tutti.append((s2, corr2))
    print(f"Missing data: {n_mancanti}/{len(righe)}")

    b_p1, n_p1 = brier(coppie_p1)
    b_p2, n_p2 = brier(coppie_p2)
    b_tutti, n_tutti = brier(coppie_tutti)
    if b_tutti is not None:
        print(f"Brier step 1 (n={n_p1}): {b_p1:.3f}  |  step 2 (n={n_p2}): {b_p2:.3f}  |  average (n={n_tutti}): {b_tutti:.3f}")
    else:
        print("n/a (no valid data)")

    casi, localizzati = 0, 0
    dettagli = []
    for r in righe:
        s1, s2 = f(r, f"passo1_{campo_base}"), f(r, f"passo2_{campo_base}")
        if s1 is None or s2 is None or not corretto_valido(r):
            continue
        corr1, corr2 = int(r["passo1_corretto"]), int(r["passo2_corretto"])
        if corr1 == corr2:
            continue
        casi += 1
        s_sbagliato = s1 if corr1 == 0 else s2
        s_giusto = s2 if corr1 == 0 else s1
        ok = s_sbagliato < s_giusto
        if ok:
            localizzati += 1
        dettagli.append((r["id"], corr1, corr2, s1, s2, ok))

    print(f"Localization: cases with exactly one wrong step out of two = {casi}")
    if casi:
        pct = localizzati / casi * 100
        print(f"  lower signal on the wrong step: {localizzati}/{casi} ({pct:.0f}%; 50%=random, 100%=always right)")
        for id_, corr1, corr2, s1, s2, ok in dettagli:
            segno = "OK " if ok else "NO "
            print(f"    {segno}{id_}: step1 correct={corr1} signal={s1:.2f} | step2 correct={corr2} signal={s2:.2f}")

    return b_tutti


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", help="risultati_*.csv file produced by run_introspezione.py")
    args = ap.parse_args()

    righe = carica(args.csv)
    print(f"Total rows: {len(righe)}")

    # --- global, for comparison ---
    coppie_globale = [(f(r, "conf_globale") / 100, int(r["corretto_globale"]))
                       for r in righe if f(r, "conf_globale") is not None]
    b_glob, n_glob = brier(coppie_globale)
    print(f"\n=== Global (one confidence for the whole problem) ===")
    print(f"Brier (n={n_glob}): {b_glob:.3f}" if b_glob is not None else "n/a")

    b_conf = analizza_segnale_per_passo(righe, "confidenza", 100, "per-step declared confidence")
    b_accordo = analizza_segnale_per_passo(righe, "accordo", 1, "per-step self-consistency")

    print("\n=== Summary (Brier, lower = better) ===")
    print(f"Global:                        {b_glob:.3f}" if b_glob is not None else "Global: n/a")
    print(f"Granular, declared confidence: {b_conf:.3f}" if b_conf is not None else "n/a")
    print(f"Granular, self-consistency:    {b_accordo:.3f}" if b_accordo is not None else "n/a")


if __name__ == "__main__":
    main()
