#!/usr/bin/env python3
"""Genera benchmark_passi.json: problemi a ESATTAMENTE 2 passi fissi, con la
verità di base per ENTRAMBI i passi (non solo la risposta finale) calcolata
qui in Python — mai scritta a mano — così è garantita corretta per
costruzione. Scopo: punto 1 della roadmap "metacognizione umana" (vedi
memoria calibrazione-llm-metacognizione-umana), introspezione granulare per
singolo passo di ragionamento invece che per intera risposta.

Due famiglie di problemi, entrambe a 2 passi:
- Matematica: problemi aritmetici in due fasi (acquisto, velocità/distanza,
  sconto percentuale), parametri scelti per dare sempre risultati interi.
- Logica: catene di due deduzioni (modus ponens concatenato: "se piove,
  Marco porta l'ombrello; se porta l'ombrello, non si bagna" ecc.), risposte
  sì/no, e progressione di giorni della settimana.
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
    assert scontato * 100 == p * (100 - s), "parametri scelti male: risultato non intero"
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
    """Modus ponens concatenato con l'antecedente sempre affermato vero:
    l'unica forma di questa catena logicamente valida senza ambiguità
    (negare l'antecedente non permetterebbe di concludere nulla di certo
    sul resto della catena, quindi quel caso non va generato)."""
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
        # Entrambe (antecedente_t -> cond1_t -> cond2_t) sono vere per
        # costruzione: chiedere la negazione dà "no" senza fallacie, perché
        # la negazione di una proposizione vera è falsa, punto logico solido.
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
    print(f"Generate {len(domande)} domande a 2 passi -> {out}")


if __name__ == "__main__":
    main()
