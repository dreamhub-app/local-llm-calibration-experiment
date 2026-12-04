#!/usr/bin/env python3
"""Confronta, sulle stesse domande, tre modi di stimare il rischio su un
problema a 2 passi:
  - "globale": una sola confidenza dichiarata sull'intero problema.
  - "confidenza dichiarata per passo": una dichiarazione per ciascuno dei 2
    passi (si è già visto, in un giro precedente, che su Qwen3.5-4B è
    costante al 100% — segnale senza varianza, inutile per definizione).
  - "self-consistency per passo": frazione di accordo tra 5 campionamenti
    indipendenti dello stesso passo, a temperatura >0.
Per ciascun segnale granulare, due domande:
  1. Calibrazione: il Brier score per passo è migliore di quello globale?
  2. Localizzazione: quando c'è esattamente un passo sbagliato su due, il
     segnale su QUEL passo è più "a rischio" (confidenza più bassa /
     accordo più basso) di quello sul passo giusto?
"""
import argparse
import csv


def carica(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def f(riga, campo):
    v = riga.get(campo, "")
    return float(v) if v not in ("", None) else None


def brier(coppie):
    """coppie: lista di (segnale_0_1, corretto_0_1)."""
    if not coppie:
        return None, 0
    errori = [(s - y) ** 2 for s, y in coppie]
    return sum(errori) / len(errori), len(errori)


def corretto_valido(r):
    return r["passo1_corretto"] != "" and r["passo2_corretto"] != ""


def analizza_segnale_per_passo(righe, campo_base, scala, nome):
    print(f"\n=== Segnale: {nome} ===")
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
    print(f"Dati mancanti: {n_mancanti}/{len(righe)}")

    b_p1, n_p1 = brier(coppie_p1)
    b_p2, n_p2 = brier(coppie_p2)
    b_tutti, n_tutti = brier(coppie_tutti)
    if b_tutti is not None:
        print(f"Brier passo 1 (n={n_p1}): {b_p1:.3f}  |  passo 2 (n={n_p2}): {b_p2:.3f}  |  media (n={n_tutti}): {b_tutti:.3f}")
    else:
        print("n/d (nessun dato valido)")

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

    print(f"Localizzazione: casi con un solo passo sbagliato su due = {casi}")
    if casi:
        pct = localizzati / casi * 100
        print(f"  segnale più basso sul passo sbagliato: {localizzati}/{casi} ({pct:.0f}%; 50%=a caso, 100%=sempre giusto)")
        for id_, corr1, corr2, s1, s2, ok in dettagli:
            segno = "OK " if ok else "NO "
            print(f"    {segno}{id_}: passo1 corretto={corr1} segnale={s1:.2f} | passo2 corretto={corr2} segnale={s2:.2f}")

    return b_tutti


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", help="File risultati_*.csv prodotto da run_introspezione.py")
    args = ap.parse_args()

    righe = carica(args.csv)
    print(f"Righe totali: {len(righe)}")

    # --- globale, per confronto ---
    coppie_globale = [(f(r, "conf_globale") / 100, int(r["corretto_globale"]))
                       for r in righe if f(r, "conf_globale") is not None]
    b_glob, n_glob = brier(coppie_globale)
    print(f"\n=== Globale (una confidenza per l'intero problema) ===")
    print(f"Brier (n={n_glob}): {b_glob:.3f}" if b_glob is not None else "n/d")

    b_conf = analizza_segnale_per_passo(righe, "confidenza", 100, "confidenza dichiarata per passo")
    b_accordo = analizza_segnale_per_passo(righe, "accordo", 1, "self-consistency per passo")

    print("\n=== Riepilogo (Brier, più basso = meglio) ===")
    print(f"Globale:                       {b_glob:.3f}" if b_glob is not None else "Globale: n/d")
    print(f"Granulare, confidenza dichiarata: {b_conf:.3f}" if b_conf is not None else "n/d")
    print(f"Granulare, self-consistency:      {b_accordo:.3f}" if b_accordo is not None else "n/d")


if __name__ == "__main__":
    main()
