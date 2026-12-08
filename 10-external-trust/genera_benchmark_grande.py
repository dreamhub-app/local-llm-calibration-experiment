#!/usr/bin/env python3
"""Generates a larger benchmark of NEW Matematica questions (never seen
by any model, never overlapping with 00-data-collection/benchmark.json
or this folder's original benchmark_sequenza.json) -- needed to repeat
the convergence/intervention analysis at a scale bigger than the
original 20-question sequence (see README's "Next steps" section).

Same spirit/style as 00-data-collection/benchmark.json (plain single-
step arithmetic, several templates mixed), ground truth computed in
Python, never hand-typed. Deduplicates against both existing benchmark
files' question texts and against itself."""
import argparse
import json
import math
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
RACCOLTA_DIR = QUESTO_DIR.parent / "00-data-collection"
SEED = 20261206


def testi_esistenti():
    esistenti = set()
    for path in (RACCOLTA_DIR / "benchmark.json", QUESTO_DIR / "benchmark_sequenza.json"):
        if path.exists():
            for item in json.loads(path.read_text(encoding="utf-8")):
                esistenti.add(item["domanda"])
    return esistenti


def moltiplicazione(rng):
    a, b = rng.randint(12, 97), rng.randint(12, 97)
    return f"Quanto fa {a} moltiplicato {b}?", [str(a * b)]


def divisione(rng):
    b = rng.randint(4, 23)
    q = rng.randint(5, 80)
    a = b * q
    return f"Quanto fa {a} diviso {b}?", [str(q)]


def radice_quadrata(rng):
    r = rng.randint(11, 40)
    return f"Qual è la radice quadrata di {r * r}?", [str(r)]


def cubo(rng):
    n = rng.randint(4, 12)
    return f"Quanto fa {n} al cubo ({n} elevato a 3)?", [str(n ** 3)]


def quadrato(rng):
    n = rng.randint(13, 31)
    return f"Quanto fa {n} al quadrato ({n} elevato a 2)?", [str(n ** 2)]


def percentuale(rng):
    base = rng.choice([80, 120, 150, 200, 240, 280, 320, 360, 400, 480])
    pct = rng.choice([5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
    return f"Quanto fa il {pct}% di {base}?", [str(int(base * pct / 100))]


def ordine_operazioni(rng):
    a, b, c = rng.randint(2, 9), rng.randint(2, 9), rng.randint(2, 9)
    return (f"Quanto fa {a} + {b} moltiplicato {c} (rispettando l'ordine delle operazioni)?",
            [str(a + b * c)])


def sottrazione(rng):
    a = rng.randint(500, 2000)
    b = rng.randint(50, 480)
    return f"Quanto fa {a} meno {b}?", [str(a - b)]


def fattoriale(rng):
    n = rng.randint(4, 8)
    return f"Quanto fa {n} fattoriale ({n}!)?", [str(math.factorial(n))]


def addizione(rng):
    a, b = rng.randint(120, 970), rng.randint(120, 970)
    return f"Quanto fa {a} più {b}?", [str(a + b)]


GENERATORI = [moltiplicazione, divisione, radice_quadrata, cubo, quadrato,
              percentuale, ordine_operazioni, sottrazione, fattoriale, addizione]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--output", default=str(QUESTO_DIR / "benchmark_grande.json"))
    ap.add_argument("--prefisso-id", default="ngr")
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
        print(f"Warning: generated only {len(domande)}/{args.n} questions "
              f"before giving up on finding new ones (too many duplicates).")
    Path(args.output).write_text(json.dumps(domande, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {len(domande)} new questions -> {args.output}")


if __name__ == "__main__":
    main()
