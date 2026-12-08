#!/usr/bin/env python3
"""Analyzes sequenza_grande.py's output (100 new questions instead of
20, run on a chosen model), generalizing both analizza_convergenza.py
and analizza_intervento.py, plus the margin-independence fix:

1. Convergence: same checks as analizza_convergenza.py (historical
   estimate range vs. expected binomial noise band, cumulative accuracy
   on the new questions only), on a sample 5x bigger.

2. Selective abstention, with the threshold TUNED ON A DEV SPLIT (the
   first --frazione-dev of the sequence) and evaluated on the held-out
   remainder -- not chosen ad hoc on the whole set as before.

3. The margin-independence fix, tested directly: batch A's margin feeds
   trust_score (as before); batch B -- drawn completely separately by
   sequenza_grande.py -- feeds an independent "true majority" check.
   Reports, on the SAME data, both (a) what the old shared-margin design
   would have found (margin_A reused for both roles: trivially
   anti-correlated with low trust, by construction) and (b) what the
   decorrelated design actually finds (batch B's majority, independent
   of why batch A's margin made trust low) -- to show directly whether
   decorrelating fixes the structural conflict or not."""
import argparse
import csv
import math
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
VERA_MAGGIORANZA = 0.6  # same convention as 07-control-loop/ and analizza_intervento.py: with 5 samples, >50% means >=3/5


def carica(path):
    with open(path) as f:
        righe = list(csv.DictReader(f))
    for r in righe:
        for campo in ("corretto", "vincitore_a_corretto", "vincitore_b_corretto", "n_storico_prima"):
            r[campo] = int(r[campo]) if r[campo] not in (None, "") else None
        for campo in ("confidenza", "margine_a", "margine_b", "accuratezza_storica_prima",
                      "confidenza_esterna", "trust_score"):
            r[campo] = float(r[campo]) if r[campo] not in (None, "") else None
    return righe


def analizza_convergenza(righe):
    con_storia = [r for r in righe if r["accuratezza_storica_prima"] is not None]
    print(f"\n=== Convergence (n={len(righe)}, {len(con_storia)} with enough history to estimate) ===")
    acc_prima = [r["accuratezza_storica_prima"] for r in con_storia]
    n_prima = [r["n_storico_prima"] for r in con_storia]
    variazioni = [abs(acc_prima[i] - acc_prima[i - 1]) for i in range(1, len(acc_prima))]
    if variazioni:
        meta = len(variazioni) // 2
        print(f"Average |step-to-step change| in the historical estimate: "
              f"first half={sum(variazioni[:meta]) / max(meta, 1):.2f}, "
              f"second half={sum(variazioni[meta:]) / max(len(variazioni) - meta, 1):.2f} points")
    print(f"Range of the historical estimate: {min(acc_prima):.1f}-{max(acc_prima):.1f} "
          f"(width {max(acc_prima) - min(acc_prima):.1f} pts), n grew {n_prima[0]}->{n_prima[-1]}")

    corretti_seq = [r["corretto"] for r in righe]
    cumulativa = []
    tot = 0
    for i, c in enumerate(corretti_seq, 1):
        tot += c
        cumulativa.append(100 * tot / i)
    print(f"Cumulative accuracy on the new sequence alone: final={cumulativa[-1]:.1f}% "
          f"vs. pre-sequence historical estimate={acc_prima[0]:.1f}%")
    p = acc_prima[0] / 100
    for n_rif in (n_prima[0], n_prima[-1]):
        se = math.sqrt(p * (1 - p) / n_rif) * 100 if 0 < p < 1 else float("nan")
        print(f"  expected binomial SE at n={n_rif}, p~{p:.2f}: ±{se:.1f} points")


def tara_soglia(dev, griglia, copertura_minima=0.4):
    migliore = (None, -1.0)
    for soglia in griglia:
        accettate = [r for r in dev if r["trust_score"] is not None and r["trust_score"] >= soglia]
        if len(accettate) < copertura_minima * len(dev):
            continue
        acc = sum(r["corretto"] for r in accettate) / len(accettate)
        if acc > migliore[1]:
            migliore = (soglia, acc)
    return migliore[0]


def analizza_intervento(righe, frazione_dev):
    con_trust = [r for r in righe if r["trust_score"] is not None]
    n_dev = int(len(con_trust) * frazione_dev)
    dev, test = con_trust[:n_dev], con_trust[n_dev:]
    print(f"\n=== Selective abstention, threshold tuned on a held-out dev split "
          f"(dev={len(dev)}, test={len(test)}) ===")

    griglia = [float(x) for x in range(30, 91, 5)]
    soglia = tara_soglia(dev, griglia)
    if soglia is None:
        print("No threshold in the grid satisfies the minimum-coverage constraint on dev; skipping.")
        return
    print(f"Threshold tuned on dev (maximizes selective accuracy, >=40% coverage): trust_score >= {soglia}")

    for nome, insieme in (("DEV (tuning set, not a fair test)", dev), ("TEST (held out)", test)):
        tot = sum(r["corretto"] for r in insieme) / len(insieme) * 100
        accettate = [r for r in insieme if r["trust_score"] >= soglia]
        astenute = [r for r in insieme if r["trust_score"] < soglia]
        acc_acc = 100 * sum(r["corretto"] for r in accettate) / len(accettate) if accettate else float("nan")
        acc_ast = 100 * sum(r["corretto"] for r in astenute) / len(astenute) if astenute else float("nan")
        copertura = 100 * len(accettate) / len(insieme)
        print(f"  [{nome}] overall accuracy={tot:.1f}% | selective accuracy on accepted "
              f"({len(accettate)}/{len(insieme)}, {copertura:.1f}% coverage)={acc_acc:.1f}% | "
              f"accuracy on abstained ({len(astenute)})={acc_ast:.1f}%")

    print(f"\n=== Margin-independence fix: does decorrelating batch A/B restore a usable overwrite path? ===")
    test_bassi = [r for r in test if r["trust_score"] < soglia]
    print(f"Low-trust TEST questions (trust_score < {soglia}): {len(test_bassi)}/{len(test)}")

    # What the OLD (shared-margin) design would see: reuse margin_A for the
    # majority-gate role it originally played in analizza_intervento.py.
    vecchio_overridabili = [r for r in test_bassi if r["margine_a"] >= VERA_MAGGIORANZA]
    print(f"  OLD design (majority gate reusing margin_A, the same margin that lowered trust): "
          f"{len(vecchio_overridabili)}/{len(test_bassi)} have a true majority available "
          f"(margin_A values on these rows: {sorted(r['margine_a'] for r in test_bassi)})")

    # What the NEW (decorrelated) design sees: an INDEPENDENT batch B margin/majority.
    nuovo_overridabili = [r for r in test_bassi if r["margine_b"] >= VERA_MAGGIORANZA]
    print(f"  NEW design (majority gate from an INDEPENDENT batch B): "
          f"{len(nuovo_overridabili)}/{len(test_bassi)} have a true majority available "
          f"(margin_B values on these rows: {sorted(r['margine_b'] for r in test_bassi)})")

    if nuovo_overridabili:
        corrette_override = sum(r["vincitore_b_corretto"] for r in nuovo_overridabili)
        corrette_greedy_su_quelle = sum(r["corretto"] for r in nuovo_overridabili)
        print(f"  Of these {len(nuovo_overridabili)}, overwriting with batch B's majority would get "
              f"{corrette_override}/{len(nuovo_overridabili)} right, vs. {corrette_greedy_su_quelle}/{len(nuovo_overridabili)} "
              f"right if greedy had been kept instead -- "
              f"{'a net gain' if corrette_override > corrette_greedy_su_quelle else ('no difference' if corrette_override == corrette_greedy_su_quelle else 'a net loss')}.")
    else:
        print("  Still zero cases: even decorrelated, this model/benchmark rarely has both "
              "low trust and a real majority at the same time -- see conclusion below.")

    # Combined 3-way policy on the test split: accept / overwrite (when a real
    # independent majority exists) / abstain (otherwise, if trust is low).
    print(f"\n=== Combined 3-way policy on TEST (accept / overwrite via batch B / abstain) ===")
    esiti = []
    for r in test:
        if r["trust_score"] >= soglia:
            esiti.append(("accept", r["corretto"]))
        elif r["margine_b"] >= VERA_MAGGIORANZA:
            esiti.append(("overwrite", r["vincitore_b_corretto"]))
        else:
            esiti.append(("abstain", None))
    for azione in ("accept", "overwrite", "abstain"):
        sotto = [e for a, e in esiti if a == azione]
        if azione == "abstain":
            print(f"  {azione:9s}: {len(sotto)} questions (not shown to the user)")
        else:
            acc = 100 * sum(sotto) / len(sotto) if sotto else float("nan")
            print(f"  {azione:9s}: {len(sotto)} questions, accuracy {acc:.1f}%")
    mostrate = [e for a, e in esiti if a != "abstain"]
    print(f"  Overall: {sum(mostrate)}/{len(mostrate)} correct among answers actually shown "
          f"({100 * len(mostrate) / len(test):.1f}% coverage)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--frazione-dev", type=float, default=0.3)
    args = ap.parse_args()

    righe = carica(Path(args.input))
    print(f"Loaded {len(righe)} rows from {args.input}")
    analizza_convergenza(righe)
    analizza_intervento(righe, args.frazione_dev)


if __name__ == "__main__":
    main()
