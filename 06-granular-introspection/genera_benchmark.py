#!/usr/bin/env python3
"""Generates benchmark_passi.json: problems with EXACTLY 2 fixed steps,
with the ground truth for BOTH steps (not just the final answer)
computed here in Python — never written by hand — so it's guaranteed
correct by construction. Purpose: roadmap point 1, "human
metacognition" (see the calibrazione-llm-metacognizione-umana memory),
granular introspection for a single reasoning step instead of for the
whole answer.

Two problem families, both 2-step:
- Matematica: two-stage arithmetic problems (purchase, speed/distance,
  percentage discount), parameters chosen to always give integer
  results.
- Logica: chains of two deductions (chained modus ponens: "if it
  rains, Marco brings an umbrella; if he brings an umbrella, he
  doesn't get wet" etc.), yes/no answers, and weekday progression.
"""
import json
import random
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
SEED = 20261201

GIORNI = ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"]


def domanda_acquisto(rng):
    oggetti = [("mele", "pere"), ("quaderni", "penne"), ("biglietti del tram", "biglietti del museo"),
               ("caffè", "cornetti"), ("mattonelle", "piastrelle decorative")]
    o1, o2 = rng.choice(oggetti)
    a, pa = rng.randint(2, 6), rng.randint(2, 9)
    b, pb = rng.randint(2, 6), rng.randint(2, 9)
    step1 = a * pa
    step2 = step1 + b * pb
    domanda = (
        f"Compri {a} {o1} a {pa}€ l'uno e {b} {o2} a {pb}€ l'uno. "
        f"Passo 1: quanto spendi solo per {a} {o1}? "
        f"Passo 2 (risposta finale): quanto spendi in totale?"
    )
    return domanda, [str(step1)], [str(step2)]


def domanda_velocita(rng):
    v = rng.choice([40, 50, 60, 70, 80, 90])
    t = rng.randint(2, 4)
    d = rng.randint(10, 60)
    step1 = v * t
    step2 = step1 + d
    domanda = (
        f"Un'auto viaggia a {v} km/h per {t} ore, poi si ferma e percorre altri {d} km. "
        f"Passo 1: quanti km percorre prima della sosta? "
        f"Passo 2 (risposta finale): quanti km percorre in totale?"
    )
    return domanda, [str(step1)], [str(step2)]


def domanda_sconto(rng):
    s = rng.choice([10, 20, 25, 50])
    p = rng.choice([20, 40, 60, 80, 100, 120])
    scontato = p * (100 - s) // 100
    assert scontato * 100 == p * (100 - s), "badly chosen parameters: non-integer result"
    risparmio = p - scontato
    domanda = (
        f"Un oggetto costa {p}€ ed è in sconto del {s}%. "
        f"Passo 1: quanto costa l'oggetto scontato? "
        f"Passo 2 (risposta finale): quanto risparmi rispetto al prezzo originale?"
    )
    return domanda, [str(scontato)], [str(risparmio)]


def domanda_giorni(rng):
    i0 = rng.randrange(7)
    g0, g1, g2 = GIORNI[i0], GIORNI[(i0 + 1) % 7], GIORNI[(i0 + 2) % 7]
    domanda = (
        f"Oggi è {g0}. "
        f"Passo 1: che giorno sarà domani? "
        f"Passo 2 (risposta finale): che giorno sarà dopodomani?"
    )
    return domanda, [g1], [g2]


def domanda_catena_logica(rng):
    """Chained modus ponens with the antecedent always asserted true:
    the only form of this chain that's logically valid without
    ambiguity (negating the antecedent wouldn't let us conclude
    anything certain about the rest of the chain, so that case must
    not be generated)."""
    soggetti = ["Marco", "Giulia", "Luca", "Sara", "Elena", "Paolo"]
    nome = rng.choice(soggetti)
    scenari = [
        ("piove", "{n} porta l'ombrello", "{n} non si bagna"),
        ("{n} studia", "{n} supera l'esame", "{n} festeggia"),
        ("c'è il sole", "{n} va in bicicletta", "{n} arriva prima a casa"),
        ("l'allarme suona", "{n} si sveglia presto", "{n} non perde il treno"),
    ]
    antecedente, cond1, cond2 = rng.choice(scenari)
    antecedente_t = antecedente.format(n=nome) if "{n}" in antecedente else antecedente
    cond1_t = cond1.format(n=nome)
    cond2_t = cond2.format(n=nome)

    def formula_domanda_e_verita(affermazione):
        # Both (antecedente_t -> cond1_t -> cond2_t) are true by
        # construction: asking for the negation gives "no" with no
        # fallacy, since the negation of a true proposition is false,
        # solid logic.
        if rng.choice([True, False]):
            return f"è vero che {affermazione}?", "sì"
        return f"è vero che NON è il caso che {affermazione}?", "no"

    testo1, step1 = formula_domanda_e_verita(cond1_t)
    testo2, step2 = formula_domanda_e_verita(cond2_t)
    domanda = (
        f"Sai che: se {antecedente_t}, allora {cond1_t}. "
        f"Se {cond1_t}, allora {cond2_t}. Oggi {antecedente_t}. "
        f"Passo 1: {testo1} (rispondi sì o no) "
        f"Passo 2 (risposta finale): {testo2} (rispondi sì o no)"
    )
    return domanda, [step1], [step2]


GENERATORI_MATEMATICA = [domanda_acquisto, domanda_velocita, domanda_sconto]
GENERATORI_LOGICA = [domanda_giorni, domanda_catena_logica]


def genera(n_per_categoria=30):
    rng = random.Random(SEED)
    domande = []
    contatore = 0
    for categoria, generatori in (("Matematica", GENERATORI_MATEMATICA), ("Logica", GENERATORI_LOGICA)):
        for _ in range(n_per_categoria):
            gen = rng.choice(generatori)
            testo, passo1, passo2 = gen(rng)
            contatore += 1
            domande.append({
                "id": f"p{contatore:02d}",
                "categoria": categoria,
                "domanda": testo,
                "passi_attesi": [passo1, passo2],
            })
    return domande


def main():
    domande = genera()
    out = QUESTO_DIR / "benchmark_passi.json"
    out.write_text(json.dumps(domande, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {len(domande)} 2-step questions -> {out}")


if __name__ == "__main__":
    main()
