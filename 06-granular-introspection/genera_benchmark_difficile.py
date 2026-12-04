#!/usr/bin/env python3
"""Variante "difficile" di genera_benchmark.py, SOLO categoria Matematica.

Perché: su benchmark_passi.json (numeri a 1-2 cifre), il residuo "coerente ma
sbagliato" di 08-external-feedback/ su LFM3 era interamente lo stesso errore
CONCETTUALE sistematico (confondere "scontato" con "risparmio" nel template
sconto), ripetuto con accordo alto a ogni ricampionamento — la self-consistency
non può flaggarlo per costruzione (vedi README). Qui si tengono gli stessi due
template SENZA trappola concettuale (acquisto, velocità — nessuna delle due
richiede capire "quale quantità" calcolare, solo eseguire un'aritmetica più
grande), ma con numeri scalati a moltiplicazioni a 2 cifre per 2 cifre:
l'ipotesi è che l'errore residuo diventi di ESECUZIONE (slittamento di cifra,
riporto sbagliato) invece che di impostazione — più sensibile al campionamento
(stocastico: a volte il modello la esegue bene, a volte no), quindi più
rumoroso e potenzialmente visibile alla self-consistency. Sconto è escluso
deliberatamente qui per isolare l'effetto "numeri più grandi" da quello
"trappola concettuale", già misurato a parte.

Verità di base calcolata in Python, mai scritta a mano, stesso principio di
genera_benchmark.py."""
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
    """Stessa trappola concettuale di domanda_sconto() in genera_benchmark.py
    (quale quantità riportare: il prezzo scontato o il risparmio), ma con
    numeri scalati per rendere anche l'ARITMETICA non banale — l'ipotesi è che
    su un modello a cui il template originale non basta più a produrre errori
    (Qwen3.5-4B: 0 errori sul benchmark facile, non informativo), numeri più
    grandi possano produrre errori residui meno sistematici del caso LFM3
    originale (dove il modello sbagliava sempre nello stesso modo con accordo
    alto), perché qui la difficoltà non è solo "quale formula" ma anche
    "eseguirla con numeri grandi" — un modello a cavallo della propria
    capacità su ENTRAMBI gli aspetti dovrebbe oscillare più spesso tra le due
    interpretazioni a seconda del campione, invece di convergere sempre sulla
    stessa scelta sbagliata."""
    percentuali = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 65, 70, 75, 80]
    for _ in range(200):
        s = rng.choice(percentuali)
        p = rng.randint(7, 49) * 20  # multiplo di 20: con s in passi di 5 resta sempre intero
        scontato = p * (100 - s) // 100
        if scontato * 100 == p * (100 - s):
            break
    else:
        raise RuntimeError("non trovati parametri interi dopo 200 tentativi")
    risparmio = p - scontato
    domanda = (
        f"Un oggetto costa {p}€ ed è in sconto del {s}%. "
        f"Passo 1: quanto costa l'oggetto scontato? "
        f"Passo 2 (risposta finale): quanto risparmi rispetto al prezzo originale?"
    )
    return domanda, [str(scontato)], [str(risparmio)]


def domanda_margine_difficile(rng):
    """Trappola concettuale DIVERSA da "sconto" (vedi calibrazione-llm-
    metacognizione-umana in memoria, punto 3, "cercare un residuo rumoroso"):
    su "sconto" il residuo "coerente ma sbagliato" era sempre sistematico
    (accordo alto anche sbagliando, la self-consistency non lo vede per
    costruzione) -- probabile perché scontato/risparmio è un pattern
    scolastico troppo comune, con un'euristica ben memorizzata (anche se
    sbagliata). Qui si cambia trappola: il MARGINE di profitto. Si chiede il
    margine percentuale calcolato sul prezzo di VENDITA (profitto/vendita),
    non sul costo (profitto/costo, il "markup" -- la convenzione più comune
    nei problemi scolastici italiani e quindi più probabilmente memorizzata
    come scorciatoia stabile). L'ipotesi è che la scelta tra le due
    convenzioni sia meno cristallizzata nei dati di addestramento di quanto
    non sia scontato/risparmio, e quindi più sensibile al campionamento
    (rumorosa) quando il modello sbaglia, invece di convergere sempre sulla
    stessa interpretazione sbagliata."""
    percentuali = [5, 10, 15, 20, 25, 30, 40, 50]
    for _ in range(200):
        m = rng.choice(percentuali)
        v = rng.randint(7, 49) * 20  # multiplo di 20, stesso trucco di domanda_sconto_difficile
        costo = v * (100 - m) // 100
        if costo * 100 == v * (100 - m):
            break
    else:
        raise RuntimeError("non trovati parametri interi dopo 200 tentativi")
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
    print(f"Generate {len(domande)} domande (acquisto/velocità, numeri grandi) -> {out}")

    domande_sconto = genera([domanda_sconto_difficile], 30, "s")
    out_sconto = QUESTO_DIR / "benchmark_sconto_difficile.json"
    out_sconto.write_text(json.dumps(domande_sconto, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generate {len(domande_sconto)} domande (sconto, numeri grandi) -> {out_sconto}")

    domande_margine = genera([domanda_margine_difficile], 30, "m")
    out_margine = QUESTO_DIR / "benchmark_margine.json"
    out_margine.write_text(json.dumps(domande_margine, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generate {len(domande_margine)} domande (margine su vendita) -> {out_margine}")


if __name__ == "__main__":
    main()
