#!/usr/bin/env python3
"""A "harder" variant of genera_benchmark.py, Matematica category ONLY.

Why: on benchmark_passi.json (1-2 digit numbers), 08-external-
feedback/'s "coherent but wrong" residual on LFM3 was entirely the
same systematic CONCEPTUAL error (confusing "discounted price" with
"savings" in the discount template), repeated with high agreement on
every resample — self-consistency can't flag that by construction (see
README). Here the same two templates WITHOUT a conceptual trap
(purchase, speed — neither requires figuring out "which quantity" to
compute, just executing bigger arithmetic) are kept, but with numbers
scaled to 2-digit by 2-digit multiplications: the hypothesis is that
the residual error becomes one of EXECUTION (a digit slip, a wrong
carry) instead of setup — more sensitive to sampling (stochastic:
sometimes the model executes it well, sometimes not), hence noisier
and potentially visible to self-consistency. Discount is deliberately
excluded here to isolate the "bigger numbers" effect from the
"conceptual trap" one, already measured separately.

Ground truth computed in Python, never written by hand, same principle
as genera_benchmark.py."""
import json
import random
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
SEED = 20261203


def domanda_acquisto_difficile(rng):
    oggetti = [("scatole di viti", "scatole di bulloni"), ("casse di bottiglie", "casse di lattine"),
               ("rotoli di cavo", "rotoli di tubo"), ("pallet di mattoni", "pallet di tegole"),
               ("lotti di componenti", "lotti di ricambi")]
    o1, o2 = rng.choice(oggetti)
    a, pa = rng.randint(7, 19), rng.randint(13, 97)
    b, pb = rng.randint(7, 19), rng.randint(13, 97)
    step1 = a * pa
    step2 = step1 + b * pb
    domanda = (
        f"Un magazzino ordina {a} {o1} a {pa}€ l'una e {b} {o2} a {pb}€ l'una. "
        f"Passo 1: quanto si spende solo per le {a} {o1}? "
        f"Passo 2 (risposta finale): quanto si spende in totale?"
    )
    return domanda, [str(step1)], [str(step2)]


def domanda_velocita_difficile(rng):
    v = rng.choice([115, 128, 134, 147, 156, 163, 172, 189])
    t = rng.randint(3, 8)
    d = rng.randint(130, 480)
    step1 = v * t
    step2 = step1 + d
    domanda = (
        f"Un treno viaggia a {v} km/h per {t} ore, poi si ferma e percorre altri {d} km. "
        f"Passo 1: quanti km percorre prima della sosta? "
        f"Passo 2 (risposta finale): quanti km percorre in totale?"
    )
    return domanda, [str(step1)], [str(step2)]


GENERATORI = [domanda_acquisto_difficile, domanda_velocita_difficile]


def domanda_sconto_difficile(rng):
    """The same conceptual trap as domanda_sconto() in genera_benchmark.py
    (which quantity to report: the discounted price or the savings),
    but with numbers scaled up to also make the ARITHMETIC non-trivial
    — the hypothesis is that on a model the original template no longer
    suffices to produce errors on (Qwen3.5-4B: 0 errors on the easy
    benchmark, uninformative), bigger numbers might produce residual
    errors less systematic than the original LFM3 case (where the
    model always erred the same way with high agreement), because here
    the difficulty isn't just "which formula" but also "executing it
    with big numbers" — a model straddling its own capability on BOTH
    aspects should oscillate more often between the two interpretations
    depending on the sample, instead of always converging on the same
    wrong choice."""
    percentuali = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 65, 70, 75, 80]
    for _ in range(200):
        s = rng.choice(percentuali)
        p = rng.randint(7, 49) * 20  # a multiple of 20: with s in steps of 5 always stays integer
        scontato = p * (100 - s) // 100
        if scontato * 100 == p * (100 - s):
            break
    else:
        raise RuntimeError("no integer parameters found after 200 attempts")
    risparmio = p - scontato
    domanda = (
        f"Un oggetto costa {p}€ ed è in sconto del {s}%. "
        f"Passo 1: quanto costa l'oggetto scontato? "
        f"Passo 2 (risposta finale): quanto risparmi rispetto al prezzo originale?"
    )
    return domanda, [str(scontato)], [str(risparmio)]


def domanda_margine_difficile(rng):
    """A DIFFERENT conceptual trap than "sconto" (see the calibrazione-
    llm-metacognizione-umana memory, point 3, "hunting for a noisy
    residual"): on "sconto" the "coherent but wrong" residual was
    always systematic (high agreement even when wrong, self-
    consistency can't see it by construction) -- likely because
    discounted-price/savings is too common a school pattern, with a
    well-memorized (if wrong) heuristic. Here the trap changes: profit
    MARGIN. Asks for the margin percentage computed on the SALE price
    (profit/sale), not on the cost (profit/cost, the "markup" -- the
    more common convention in Italian school problems and therefore
    more likely memorized as a stable shortcut). The hypothesis is
    that the choice between the two conventions is less crystallized
    in the training data than discounted-price/savings is, and
    therefore more sensitive to sampling (noisy) when the model errs,
    instead of always converging on the same wrong interpretation."""
    percentuali = [5, 10, 15, 20, 25, 30, 40, 50]
    for _ in range(200):
        m = rng.choice(percentuali)
        v = rng.randint(7, 49) * 20  # a multiple of 20, same trick as domanda_sconto_difficile
        costo = v * (100 - m) // 100
        if costo * 100 == v * (100 - m):
            break
    else:
        raise RuntimeError("no integer parameters found after 200 attempts")
    profitto = v - costo
    domanda = (
        f"Un negoziante compra un oggetto a {costo}€ e lo rivende a {v}€. "
        f"Passo 1: quanto guadagna il negoziante (il profitto in euro)? "
        f"Passo 2 (risposta finale): che percentuale del prezzo DI VENDITA "
        f"rappresenta questo profitto?"
    )
    return domanda, [str(profitto)], [str(m)]


def genera(generatori, n, prefisso):
    rng = random.Random(SEED)
    domande = []
    for i in range(1, n + 1):
        gen = rng.choice(generatori)
        testo, passo1, passo2 = gen(rng)
        domande.append({
            "id": f"{prefisso}{i:02d}",
            "categoria": "Matematica",
            "domanda": testo,
            "passi_attesi": [passo1, passo2],
        })
    return domande


def main():
    domande = genera(GENERATORI, 30, "d")
    out = QUESTO_DIR / "benchmark_matematica_difficile.json"
    out.write_text(json.dumps(domande, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {len(domande)} questions (purchase/speed, big numbers) -> {out}")

    domande_sconto = genera([domanda_sconto_difficile], 30, "s")
    out_sconto = QUESTO_DIR / "benchmark_sconto_difficile.json"
    out_sconto.write_text(json.dumps(domande_sconto, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {len(domande_sconto)} questions (discount, big numbers) -> {out_sconto}")

    domande_margine = genera([domanda_margine_difficile], 30, "m")
    out_margine = QUESTO_DIR / "benchmark_margine.json"
    out_margine.write_text(json.dumps(domande_margine, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {len(domande_margine)} questions (margin on sale price) -> {out_margine}")


if __name__ == "__main__":
    main()
