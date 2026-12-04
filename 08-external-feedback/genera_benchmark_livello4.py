#!/usr/bin/env python3
"""Benchmark "livello 4": stesso spirito di
06-granular-introspection/genera_benchmark_difficile.py (acquisto/velocità,
pura esecuzione aritmetica, NESSUNA trappola concettuale), ma scalato ancora:
moltiplicazioni a 3 cifre per 2 cifre invece di 2 per 2. Motivazione (vedi
README di 08-external-feedback/, sezione "Prossimi passi"): su 2 cifre per 2
cifre sia LFM3 sia Qwen3.5-4B erano quasi al soffitto una volta chiesta
l'espressione (73-100%) — qui si cerca un compito dove restino errori di
ESECUZIONE anche su un modello medio/forte (Qwen3.5-4B, e stavolta anche
Qwen3.5-9B come controllo "forte").

Verità di base calcolata in Python, mai scritta a mano."""
import json
import random
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
SEED = 20261204


def domanda_acquisto_l4(rng):
    oggetti = [("scatole di viti", "scatole di bulloni"), ("casse di bottiglie", "casse di lattine"),
               ("rotoli di cavo", "rotoli di tubo"), ("pallet di mattoni", "pallet di tegole"),
               ("lotti di componenti", "lotti di ricambi")]
    o1, o2 = rng.choice(oggetti)
    a, pa = rng.randint(120, 480), rng.randint(23, 89)
    b, pb = rng.randint(120, 480), rng.randint(23, 89)
    step1 = a * pa
    step2 = step1 + b * pb
    domanda = (
        f"Un magazzino ordina {a} {o1} a {pa}€ l'una e {b} {o2} a {pb}€ l'una. "
        f"Passo 1: quanto si spende solo per le {a} {o1}? "
        f"Passo 2 (risposta finale): quanto si spende in totale?"
    )
    return domanda, [str(step1)], [str(step2)]


def domanda_velocita_l4(rng):
    v = rng.choice([213, 237, 254, 268, 289, 312, 326, 341])
    t = rng.randint(11, 29)
    d = rng.randint(1300, 4800)
    step1 = v * t
    step2 = step1 + d
    domanda = (
        f"Un treno viaggia a {v} km/h per {t} ore, poi si ferma e percorre altri {d} km. "
        f"Passo 1: quanti km percorre prima della sosta? "
        f"Passo 2 (risposta finale): quanti km percorre in totale?"
    )
    return domanda, [str(step1)], [str(step2)]


GENERATORI = [domanda_acquisto_l4, domanda_velocita_l4]


def main():
    rng = random.Random(SEED)
    domande = []
    for i in range(1, 31):
        gen = rng.choice(GENERATORI)
        testo, passo1, passo2 = gen(rng)
        domande.append({
            "id": f"l4_{i:02d}",
            "categoria": "Matematica",
            "domanda": testo,
            "passi_attesi": [passo1, passo2],
        })
    out = QUESTO_DIR / "benchmark_livello4.json"
    out.write_text(json.dumps(domande, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generate {len(domande)} domande (acquisto/velocità, 3x2 cifre) -> {out}")


if __name__ == "__main__":
    main()
