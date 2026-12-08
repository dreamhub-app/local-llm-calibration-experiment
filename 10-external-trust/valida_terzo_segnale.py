#!/usr/bin/env python3
"""Validates whether the third signal (flag_verifica, from
raccolta_terzo_segnale.py) actually improves confidenza_esterna, now
that it's available for real instead of always None. Same leave-one-
out methodology as valida_trust_score.py (gamma frozen at 0.3, already
tuned there on the original 240-question benchmark -- not re-tuned
here, to keep this a genuine test of the third signal alone, not of a
re-fitted formula)."""
import csv
import sys
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR))
from trust_score import confidenza_esterna, trust_score, applica_flag_verifica  # noqa: E402
from valida_trust_score import brier, pearson  # noqa: E402

GAMMA = 0.3


def carica(csv_path):
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        if r.get("confidenza_dichiarata") in (None, "") or r.get("margine") in (None, ""):
            continue
        flag = r.get("flag_verifica")
        out.append({
            "id": r["id"],
            "corretto": int(r["corretto"]),
            "confidenza": float(r["confidenza_dichiarata"]),
            "margine": float(r["margine"]),
            "flag_verifica": None if flag in (None, "") else bool(int(flag)),
        })
    return out


def leave_one_out(righe):
    n = len(righe)
    loo = {}
    for i, r in enumerate(righe):
        altre = righe[:i] + righe[i + 1:]
        acc_loo = 100 * sum(a["corretto"] for a in altre) / len(altre)
        marg_loo = sum(a["margine"] for a in altre) / len(altre)
        loo[r["id"]] = (acc_loo, marg_loo)
    return loo


def valuta(nome_modello, righe):
    loo = leave_one_out(righe)
    corretti = [r["corretto"] for r in righe]
    dichiarata = [r["confidenza"] for r in righe]

    senza_flag, con_flag, ts_senza, ts_con = [], [], [], []
    for i, r in enumerate(righe):
        acc_loo, marg_loo = loo[r["id"]]
        ce = confidenza_esterna(acc_loo, r["margine"], marg_loo, GAMMA)
        senza_flag.append(ce)
        ts_senza.append(trust_score(r["confidenza"], ce))
        altre = righe[:i] + righe[i + 1:]
        mai_falso = not any(a["flag_verifica"] is False for a in altre)
        ce_flag = applica_flag_verifica(ce, r["flag_verifica"], mai_falso)
        con_flag.append(ce_flag)
        ts_con.append(trust_score(r["confidenza"], ce_flag))

    n_con_flag = sum(1 for r in righe if r["flag_verifica"] is not None)
    n_incoerenti = sum(1 for r in righe if r["flag_verifica"] is False)
    errore_reale = [abs(c - 100 * k) for c, k in zip(dichiarata, corretti)]

    print(f"\n=== {nome_modello} (n={len(righe)}, flag_verifica available on {n_con_flag}/{len(righe)}, "
          f"{n_incoerenti} flagged incoherent) ===")
    print(f"Brier declared confidence                          : {brier(dichiarata, corretti):.3f}")
    print(f"Brier confidenza_esterna WITHOUT the 3rd signal     : {brier(senza_flag, corretti):.3f}")
    print(f"Brier confidenza_esterna WITH the 3rd signal        : {brier(con_flag, corretti):.3f}")
    print(f"Pearson(trust_score, real error) WITHOUT 3rd signal : {pearson(ts_senza, errore_reale):+.2f}")
    print(f"Pearson(trust_score, real error) WITH 3rd signal    : {pearson(ts_con, errore_reale):+.2f}")

    # Where the two estimates actually differ (the flag had something to say).
    diffs = [(r["id"], s, c) for r, s, c in zip(righe, senza_flag, con_flag) if abs(s - c) > 0.01]
    print(f"Questions where the 3rd signal changed the estimate: {len(diffs)}")
    for id_, s, c in diffs:
        print(f"  {id_}: {s:.1f} -> {c:.1f}")


def main():
    for etichetta, nome in [("lfm3", "LFM3-1.7B"), ("qwen35_4b", "Qwen3.5-4B"), ("qwen35_9b", "Qwen3.5-9B")]:
        path = QUESTO_DIR / f"risultati_terzo_segnale_{etichetta}.csv"
        if not path.exists():
            print(f"(missing: {path.name}, skipped)")
            continue
        righe = carica(path)
        valuta(nome, righe)


if __name__ == "__main__":
    main()
