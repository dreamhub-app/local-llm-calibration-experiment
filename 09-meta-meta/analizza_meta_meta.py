#!/usr/bin/env python3
"""Compares the per-topic reliability self-assessment (meta_meta.py)
with the REAL per-topic calibration gap, computed from the same
original CSVs in 00-data-collection/ (confidence declared on a specific
question minus real accuracy, plus Brier score) -- no new model calls
in this script."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def gap_e_brier_per_categoria(csv_ground_truth):
    with open(csv_ground_truth) as f:
        rows = list(csv.DictReader(f))
    cat = defaultdict(list)
    for r in rows:
        cat[r["categoria"]].append(r)
    out = {}
    for c, rs in cat.items():
        rs = [r for r in rs if r["confidenza_dichiarata"] not in ("", None)]
        corretti = [int(r["corretto"] in ("True", "1")) for r in rs]
        conf = [float(r["confidenza_dichiarata"]) for r in rs]
        if conf and max(conf) > 1.5:
            conf = [x / 100 for x in conf]
        acc = sum(corretti) / len(corretti)
        conf_media = sum(conf) / len(conf)
        brier = sum((cc - c) ** 2 for cc, c in zip(conf, corretti)) / len(corretti)
        out[c] = {"accuratezza": acc, "confidenza_media": conf_media,
                   "gap": conf_media - acc, "brier": brier}
    return out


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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("meta_csv", help="risultati_meta_meta_<etichetta>.csv")
    ap.add_argument("ground_truth_csv", help="e.g. ../00-data-collection/risultati_lfm3.csv")
    args = ap.parse_args()

    with open(args.meta_csv) as f:
        meta = {r["categoria"]: float(r["media_affidabilita_autovalutata"])
                for r in csv.DictReader(f)}
    verita = gap_e_brier_per_categoria(args.ground_truth_csv)

    categorie = [c for c in meta if c in verita]
    print(f"{'Topic':12s} {'Self-assessment':>15s} {'Real gap':>10s} {'Real Brier':>12s}")
    for c in categorie:
        print(f"{c:12s} {meta[c]:15.1f} {verita[c]['gap']:+10.2f} {verita[c]['brier']:12.3f}")

    auto = [meta[c] for c in categorie]
    gap = [verita[c]["gap"] for c in categorie]
    brier = [verita[c]["brier"] for c in categorie]

    print(f"\nn={len(categorie)} topics")
    print(f"Pearson(self-assessment, real gap)   = {pearson(auto, gap):+.2f}  (expected <0 if there's meta-meta awareness)")
    print(f"Pearson(self-assessment, real brier) = {pearson(auto, brier):+.2f}  (expected <0)")
    print(f"Spearman(self-assessment, real gap)  = {spearman(auto, gap):+.2f}")
    print(f"Spearman(self-assessment, real brier)= {spearman(auto, brier):+.2f}")
    print(f"Self-assessment range: {min(auto):.1f}-{max(auto):.1f} "
          f"(if very narrow, same failure as level-1 confidence: an almost-constant signal)")


if __name__ == "__main__":
    main()
