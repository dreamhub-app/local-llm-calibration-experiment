#!/usr/bin/env python3
"""Option 1 - interventions without touching the model.

Two techniques, both evaluated with cross-validation (5 folds, out-of-
fold) for an honest, non-optimistic Brier score given the small sample
(60 questions per model):

1. Recalibration (Platt scaling): the model's declared confidence
   alone, passed through a 1D logistic regression that "straightens"
   it based on the real errors observed.
2. Composite signal: the three collected signatures (declared
   confidence, entropy-based confidence, self-consistency) combined
   with a 3-variable logistic regression.

Reads the CSVs from ../00-data-collection/risultati_<etichetta>.csv —
never modifies them.
"""
import csv
import math
from pathlib import Path

import numpy as np

CARTELLA_DATI = Path(__file__).resolve().parent.parent / "00-data-collection"


def carica(etichetta):
    path = CARTELLA_DATI / f"risultati_{etichetta}.csv"
    with open(path, encoding="utf-8") as f:
        righe = list(csv.DictReader(f))

    conf_dich, conf_entr, selfcons, y = [], [], [], []
    for r in righe:
        try:
            cd = float(r["confidenza_dichiarata"]) / 100
            e = float(r["entropia"])
            sc = float(r["self_consistency"])
            corretto = float(r["corretto"])
        except (ValueError, KeyError):
            continue  # a row with a missing field (e.g. invalid confidence JSON)
        ce = max(0.0, min(1.0, math.exp(-e)))  # entropy -> pseudo-confidence 0-1
        conf_dich.append(cd)
        conf_entr.append(ce)
        selfcons.append(sc)
        y.append(corretto)
    return (np.array(conf_dich), np.array(conf_entr), np.array(selfcons), np.array(y))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_logreg(X, y, lr=0.3, epoche=3000, l2=1e-3):
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(d + 1)
    for _ in range(epoche):
        p = sigmoid(Xb @ w)
        reg = l2 * np.r_[0.0, w[1:]]
        grad = Xb.T @ (p - y) / n + reg
        w -= lr * grad
    return w


def predici(X, w):
    Xb = np.hstack([np.ones((X.shape[0], 1)), X])
    return sigmoid(Xb @ w)


def cv_out_of_fold(X, y, k=5, seed=0):
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    fold = np.array_split(idx, k)
    oof = np.zeros(n)
    for i in range(k):
        test = fold[i]
        train = np.concatenate([fold[j] for j in range(k) if j != i])
        w = fit_logreg(X[train], y[train])
        oof[test] = predici(X[test], w)
    return oof


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def tabella_bucket(p, y, ampiezza=20):
    righe = []
    p100 = (p * 100).astype(int)
    for inizio in range(0, 100, ampiezza):
        fine = min(100, inizio + ampiezza) - 1
        mask = (p100 >= inizio) & (p100 <= fine if fine < 99 else p100 <= 100)
        n = int(mask.sum())
        if n == 0:
            continue
        acc = float(y[mask].mean())
        righe.append((inizio, fine, n, acc))
    return righe


def valuta(etichetta):
    conf_dich, conf_entr, selfcons, y = carica(etichetta)
    n = len(y)
    print(f"\n{'=' * 64}\n{etichetta.upper()}  (n={n} questions with complete data)\n{'=' * 64}")

    # --- baseline: declared confidence as-is, no correction ---
    b_grezza = brier(conf_dich, y)
    print(f"\n  Declared confidence, RAW             Brier = {b_grezza:.3f}")

    # --- 1. Platt scaling on declared confidence alone ---
    X_platt = conf_dich.reshape(-1, 1)
    oof_platt = cv_out_of_fold(X_platt, y)
    b_platt = brier(oof_platt, y)
    miglioramento = (b_grezza - b_platt) / b_grezza * 100 if b_grezza else 0
    print(f"  Declared confidence, RECALIBRATED    Brier = {b_platt:.3f}"
          f"   ({miglioramento:+.0f}% vs. raw)")
    for ini, fine, cnt, acc in tabella_bucket(oof_platt, y):
        print(f"      {ini:3d}-{fine:3d}%  (n={cnt:2d})  ->  real accuracy {acc*100:5.1f}%")

    # --- 2. Composite signal: confidence + entropy + self-consistency ---
    X_comp = np.column_stack([conf_dich, conf_entr, selfcons])
    oof_comp = cv_out_of_fold(X_comp, y)
    b_comp = brier(oof_comp, y)
    miglioramento2 = (b_grezza - b_comp) / b_grezza * 100 if b_grezza else 0
    print(f"\n  Composite signal (3 signatures together)  Brier = {b_comp:.3f}"
          f"   ({miglioramento2:+.0f}% vs. raw confidence)")
    for ini, fine, cnt, acc in tabella_bucket(oof_comp, y):
        print(f"      {ini:3d}-{fine:3d}%  (n={cnt:2d})  ->  real accuracy {acc*100:5.1f}%")

    # average composite weights (fit on all data, indicative only)
    w_finale = fit_logreg(X_comp, y)
    print(f"\n  Composite weights (full fit, indicative only): "
          f"confidence={w_finale[1]:+.2f}  entropy={w_finale[2]:+.2f}  self-consistency={w_finale[3]:+.2f}")


if __name__ == "__main__":
    for etichetta in ("lfm3", "qwen35"):
        valuta(etichetta)
