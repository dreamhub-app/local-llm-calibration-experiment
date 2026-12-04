#!/usr/bin/env python3
"""Valida trust_score.py sui dati GIA' raccolti in 00-data-collection/ --
zero nuove chiamate al modello. Per ogni domanda, calcola accuratezza
storica di categoria e margine medio di categoria in leave-one-out
(escludendo la domanda stessa, altrimenti la statistica includerebbe
l'etichetta che si sta cercando di predire).

Metodologia di validazione "onesta" come richiesto: gamma (l'unico
parametro libero della formula) viene tarato SOLO sui dati di LFM3
(grid search che minimizza il Brier di confidenza_esterna), poi congelato e
applicato INVARIATO a Qwen3.5-9B -- un vero test fuori campione, non una
ri-validazione sugli stessi dati con cui si è tarata la formula."""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
RACCOLTA_DIR = QUESTO_DIR.parent / "00-data-collection"
sys.path.insert(0, str(QUESTO_DIR))
from trust_score import confidenza_esterna, trust_score  # noqa: E402


def carica(csv_path):
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        conf = r.get("confidenza_dichiarata")
        marg = r.get("self_consistency")
        if conf in (None, "") or marg in (None, ""):
            continue
        out.append({
            "id": r["id"],
            "categoria": r["categoria"],
            "corretto": int(r["corretto"] in ("True", "1")),
            "confidenza": float(conf),
            "margine": float(marg),
        })
    return out


def stats_leave_one_out(righe):
    """Per ciascuna domanda, ritorna (acc_loo_pct, margine_medio_loo) calcolati
    sulle ALTRE domande della stessa categoria."""
    per_categoria = defaultdict(list)
    for r in righe:
        per_categoria[r["categoria"]].append(r)
    loo = {}
    for cat, rs in per_categoria.items():
        n = len(rs)
        for i, r in enumerate(rs):
            altre = rs[:i] + rs[i + 1:]
            acc_loo = 100 * sum(a["corretto"] for a in altre) / len(altre)
            marg_loo = sum(a["margine"] for a in altre) / len(altre)
            loo[r["id"]] = (acc_loo, marg_loo)
    return loo


def brier(stime_pct, corretti):
    return sum(((s / 100 - c) ** 2 for s, c in zip(stime_pct, corretti))) / len(corretti)


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return cov / (sx * sy) if sx > 0 and sy > 0 else float("nan")


def spearman(xs, ys):
    def rank(v):
        ordine = sorted(range(len(v)), key=lambda i: v[i])
        r = [0] * len(v)
        for pos, i in enumerate(ordine):
            r[i] = pos + 1
        return r
    return pearson(rank(xs), rank(ys))


def calcola_tutto(righe, gamma):
    loo = stats_leave_one_out(righe)
    out = []
    for r in righe:
        acc_loo, marg_loo = loo[r["id"]]
        ce = confidenza_esterna(acc_loo, r["margine"], marg_loo, gamma)
        ts = trust_score(r["confidenza"], ce)
        errore_reale = abs(r["confidenza"] - 100 * r["corretto"])
        out.append({**r, "confidenza_esterna": ce, "trust_score": ts, "errore_reale": errore_reale})
    return out


def gap_reale_per_categoria(righe):
    per_cat = defaultdict(list)
    for r in righe:
        per_cat[r["categoria"]].append(r)
    out = {}
    for cat, rs in per_cat.items():
        acc = sum(r["corretto"] for r in rs) / len(rs)
        conf = sum(r["confidenza"] for r in rs) / len(rs)
        out[cat] = conf - 100 * acc
    return out


def tara_gamma_su(righe, griglia=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)):
    loo = stats_leave_one_out(righe)
    migliore = (None, float("inf"))
    for gamma in griglia:
        stime = []
        corretti = []
        for r in righe:
            acc_loo, marg_loo = loo[r["id"]]
            stime.append(confidenza_esterna(acc_loo, r["margine"], marg_loo, gamma))
            corretti.append(r["corretto"])
        b = brier(stime, corretti)
        if b < migliore[1]:
            migliore = (gamma, b)
    return migliore


def riporta(nome_modello, righe, gamma, brier_dichiarata_nota=None, brier_composito_noto=None):
    dati = calcola_tutto(righe, gamma)
    corretti = [d["corretto"] for d in dati]
    brier_dichiarata = brier([d["confidenza"] for d in dati], corretti)
    brier_esterna = brier([d["confidenza_esterna"] for d in dati], corretti)

    print(f"\n=== {nome_modello} (n={len(dati)}, gamma={gamma}) ===")
    print(f"Brier confidenza dichiarata (dal modello)       : {brier_dichiarata:.3f}"
          + (f"  [atteso noto: {brier_dichiarata_nota}]" if brier_dichiarata_nota else ""))
    print(f"Brier confidenza_esterna (storico+margine, LOO) : {brier_esterna:.3f}"
          + (f"  [rif. segnale composito 01-post-hoc: {brier_composito_noto}]" if brier_composito_noto else ""))

    ts = [d["trust_score"] for d in dati]
    err = [d["errore_reale"] for d in dati]
    print(f"Pearson(trust_score, errore_reale_per_domanda)  : {pearson(ts, err):+.2f}  (atteso <0: trust basso -> errore reale alto)")
    print(f"Spearman(trust_score, errore_reale_per_domanda) : {spearman(ts, err):+.2f}")

    gap = gap_reale_per_categoria(righe)
    per_cat_ts = defaultdict(list)
    for d in dati:
        per_cat_ts[d["categoria"]].append(d["trust_score"])
    categorie = sorted(gap)
    media_ts = [sum(per_cat_ts[c]) / len(per_cat_ts[c]) for c in categorie]
    gap_vals = [gap[c] for c in categorie]
    print(f"Pearson(trust_score medio per categoria, gap reale) : {pearson(media_ts, gap_vals):+.2f}"
          f"  (rif. 09-meta-meta/ scelta forzata: LFM3 -0.76, Qwen3.5-9B +0.75)")
    print(f"{'Categoria':12s} {'trust medio':>12s} {'gap reale':>10s}")
    for c in categorie:
        print(f"{c:12s} {sum(per_cat_ts[c]) / len(per_cat_ts[c]):12.1f} {gap[c]:+10.2f}")
    return dati


def correlazioni_per_categoria(nome_modello, dati):
    """Il Pearson aggregato su tutte e 6 le categorie insieme puo' mascherare
    categorie dove il segnale e' forte e altre dove e' assente. Qui si
    ricalcola SEPARATAMENTE dentro ciascuna categoria (n~37-40 per modello)."""
    per_cat = defaultdict(list)
    for d in dati:
        per_cat[d["categoria"]].append(d)
    print(f"\n--- {nome_modello}: Pearson/Spearman(trust_score, errore_reale) DENTRO ciascuna categoria ---")
    print(f"{'Categoria':12s} {'n':>4s} {'Pearson':>9s} {'Spearman':>9s} {'% corretto':>11s}")
    for c in sorted(per_cat):
        rs = per_cat[c]
        ts = [r["trust_score"] for r in rs]
        err = [r["errore_reale"] for r in rs]
        pc = pearson(ts, err)
        sc = spearman(ts, err)
        pct_corretto = 100 * sum(r["corretto"] for r in rs) / len(rs)
        pc_s = f"{pc:+.2f}" if pc == pc else "n/d (var=0)"
        sc_s = f"{sc:+.2f}" if sc == sc else "n/d (var=0)"
        print(f"{c:12s} {len(rs):4d} {pc_s:>9s} {sc_s:>9s} {pct_corretto:10.1f}%")


def main():
    lfm3 = carica(RACCOLTA_DIR / "risultati_lfm3.csv")
    qwen = carica(RACCOLTA_DIR / "risultati_qwen35.csv")

    gamma, brier_taratura = tara_gamma_su(lfm3)
    print(f"Gamma tarato SOLO su LFM3 (grid search, minimizza Brier LOO): {gamma} (Brier={brier_taratura:.3f})")
    print("Applicato INVARIATO a Qwen3.5-9B qui sotto -- nessuna nuova taratura su quei dati.")

    dati_lfm3 = riporta("LFM3-1.7B (taratura)", lfm3, gamma,
                         brier_dichiarata_nota=0.262, brier_composito_noto=0.179)
    dati_qwen = riporta("Qwen3.5-9B (fuori campione)", qwen, gamma,
                         brier_dichiarata_nota=0.068, brier_composito_noto=0.041)

    correlazioni_per_categoria("LFM3-1.7B", dati_lfm3)
    correlazioni_per_categoria("Qwen3.5-9B", dati_qwen)


if __name__ == "__main__":
    main()
