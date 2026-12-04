#!/usr/bin/env python3
"""Validates trust_score.py on data ALREADY collected in
00-data-collection/ -- zero new model calls. For each question,
computes the category's historical accuracy and average category
margin leave-one-out (excluding the question itself, otherwise the
statistic would include the very label it's trying to predict).

An "honest" validation methodology as requested: gamma (the formula's
only free parameter) is tuned ONLY on LFM3's data (a grid search
minimizing confidenza_esterna's Brier), then frozen and applied
UNCHANGED to Qwen3.5-9B -- a true out-of-sample test, not a
re-validation on the same data the formula was tuned on."""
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
    """For each question, returns (acc_loo_pct, average_margin_loo)
    computed over the OTHER questions in the same category."""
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
    print(f"Brier declared confidence (from the model)       : {brier_dichiarata:.3f}"
          + (f"  [known expected: {brier_dichiarata_nota}]" if brier_dichiarata_nota else ""))
    print(f"Brier confidenza_esterna (history+margin, LOO)    : {brier_esterna:.3f}"
          + (f"  [ref. 01-post-hoc composite signal: {brier_composito_noto}]" if brier_composito_noto else ""))

    ts = [d["trust_score"] for d in dati]
    err = [d["errore_reale"] for d in dati]
    print(f"Pearson(trust_score, per-question real error)   : {pearson(ts, err):+.2f}  (expected <0: low trust -> high real error)")
    print(f"Spearman(trust_score, per-question real error)  : {spearman(ts, err):+.2f}")

    gap = gap_reale_per_categoria(righe)
    per_cat_ts = defaultdict(list)
    for d in dati:
        per_cat_ts[d["categoria"]].append(d["trust_score"])
    categorie = sorted(gap)
    media_ts = [sum(per_cat_ts[c]) / len(per_cat_ts[c]) for c in categorie]
    gap_vals = [gap[c] for c in categorie]
    print(f"Pearson(average per-category trust_score, real gap) : {pearson(media_ts, gap_vals):+.2f}"
          f"  (ref. 09-meta-meta/ forced choice: LFM3 -0.76, Qwen3.5-9B +0.75)")
    print(f"{'Category':12s} {'avg trust':>12s} {'real gap':>10s}")
    for c in categorie:
        print(f"{c:12s} {sum(per_cat_ts[c]) / len(per_cat_ts[c]):12.1f} {gap[c]:+10.2f}")
    return dati


def correlazioni_per_categoria(nome_modello, dati):
    """The aggregate Pearson over all 6 categories together can mask
    categories where the signal is strong and others where it's
    absent. Here it's recomputed SEPARATELY within each category
    (n~37-40 per model)."""
    per_cat = defaultdict(list)
    for d in dati:
        per_cat[d["categoria"]].append(d)
    print(f"\n--- {nome_modello}: Pearson/Spearman(trust_score, real_error) WITHIN each category ---")
    print(f"{'Category':12s} {'n':>4s} {'Pearson':>9s} {'Spearman':>9s} {'% correct':>11s}")
    for c in sorted(per_cat):
        rs = per_cat[c]
        ts = [r["trust_score"] for r in rs]
        err = [r["errore_reale"] for r in rs]
        pc = pearson(ts, err)
        sc = spearman(ts, err)
        pct_corretto = 100 * sum(r["corretto"] for r in rs) / len(rs)
        pc_s = f"{pc:+.2f}" if pc == pc else "n/a (var=0)"
        sc_s = f"{sc:+.2f}" if sc == sc else "n/a (var=0)"
        print(f"{c:12s} {len(rs):4d} {pc_s:>9s} {sc_s:>9s} {pct_corretto:10.1f}%")


def main():
    lfm3 = carica(RACCOLTA_DIR / "risultati_lfm3.csv")
    qwen = carica(RACCOLTA_DIR / "risultati_qwen35.csv")

    gamma, brier_taratura = tara_gamma_su(lfm3)
    print(f"Gamma tuned ONLY on LFM3 (grid search, minimizes LOO Brier): {gamma} (Brier={brier_taratura:.3f})")
    print("Applied UNCHANGED to Qwen3.5-9B below -- no new tuning on that data.")

    dati_lfm3 = riporta("LFM3-1.7B (tuning)", lfm3, gamma,
                         brier_dichiarata_nota=0.262, brier_composito_noto=0.179)
    dati_qwen = riporta("Qwen3.5-9B (out-of-sample)", qwen, gamma,
                         brier_dichiarata_nota=0.068, brier_composito_noto=0.041)

    correlazioni_per_categoria("LFM3-1.7B", dati_lfm3)
    correlazioni_per_categoria("Qwen3.5-9B", dati_qwen)


if __name__ == "__main__":
    main()
