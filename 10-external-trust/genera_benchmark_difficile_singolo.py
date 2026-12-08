#!/usr/bin/env python3
"""A harder SINGLE-STEP Matematica benchmark (bigger numbers than
genera_benchmark_grande.py's, same templates/style), meant specifically
to give Qwen3.5-9B enough real errors to study the margin-independence
fix on -- on the 100 "easy" new questions it was accurate enough
(91.4%) that only 3 test questions ever had low trust, too few to see
whether decorrelating batch A/B helps there. Deliberately kept SINGLE-
step (unlike `08-external-feedback/benchmark_livello4.json`) so the
terse-call ground truth stays the stable, reproducible one this
project's main pipeline already relies on (see
`raccolta_terzo_segnale_singolo.py`'s docstring for why a 2-step
question's terse-call correctness turned out to be unstable across
reruns -- not a risk here, since these are still single questions, just
with bigger numbers)."""
import argparse
import json
import math
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
RACCOLTA_DIR = QUESTO_DIR.parent / "00-data-collection"
SEED = 20261206_2


def testi_esistenti():
    esistenti = set()
    for path in (RACCOLTA_DIR / "benchmark.json", QUESTO_DIR / "benchmark_sequenza.json",
                 QUESTO_DIR / "benchmark_grande.json"):
        if path.exists():
            for item in json.loads(path.read_text(encoding="utf-8")):
                esistenti.add(item["domanda"])
    return esistenti


def moltiplicazione_dura(rng):
    a, b = rng.randint(120, 970), rng.randint(23, 89)
    return f"Quanto fa {a} moltiplicato {b}?", [str(a * b)]


def divisione_dura(rng):
    b = rng.randint(13, 47)
    q = rng.randint(23, 97)
    a = b * q
    return f"Quanto fa {a} diviso {b}?", [str(q)]


def percentuale_dura(rng):
    base = rng.randint(340, 2870)
    pct = rng.choice([7, 12, 17, 23, 28, 33, 38, 42, 47, 53, 58, 63])
    valore = base * pct / 100
    if valore != int(valore):
        return percentuale_dura(rng)
    return f"Quanto fa il {pct}% di {base}?", [str(int(valore))]


def ordine_operazioni_duro(rng):
    a, b, c, d = rng.randint(10, 90), rng.randint(2, 19), rng.randint(2, 19), rng.randint(5, 40)
    return (f"Quanto fa {a} + {b} moltiplicato {c} meno {d} (rispettando l'ordine delle operazioni)?",
            [str(a + b * c - d)])


def sottrazione_dura(rng):
    a = rng.randint(5000, 29000)
    b = rng.randint(480, 4800)
    return f"Quanto fa {a} meno {b}?", [str(a - b)]


def potenza_dura(rng):
    base = rng.randint(3, 9)
    esp = rng.randint(5, 7)
    return f"Quanto fa {base} elevato alla {esp}a potenza ({base}^{esp})?", [str(base ** esp)]


GENERATORI = [moltiplicazione_dura, divisione_dura, percentuale_dura,
              ordine_operazioni_duro, sottrazione_dura, potenza_dura]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--output", default=str(QUESTO_DIR / "benchmark_grande_difficile.json"))
    ap.add_argument("--prefisso-id", default="ndif")
    args = ap.parse_args()

    import random
    rng = random.Random(SEED)
    usati = testi_esistenti()
    domande = []
    tentativi = 0
    while len(domande) < args.n and tentativi < args.n * 50:
        tentativi += 1
        gen = rng.choice(GENERATORI)
        testo, risposte = gen(rng)
        if testo in usati:
            continue
        usati.add(testo)
        domande.append({
            "id": f"{args.prefisso_id}{len(domande) + 1:03d}",
            "categoria": "Matematica",
            "domanda": testo,
            "risposte_accettate": risposte,
        })
    if len(domande) < args.n:
        print(f"Warning: generated only {len(domande)}/{args.n} questions.")
    Path(args.output).write_text(json.dumps(domande, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {len(domande)} new harder questions -> {args.output}")


if __name__ == "__main__":
    main()
