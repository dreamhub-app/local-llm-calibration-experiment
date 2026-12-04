#!/usr/bin/env python3
"""Primo tentativo di scoping del punto 4 della roadmap "metacognizione
umana" -- "meta-meta awareness" (sapere i limiti della propria
metacognizione), finora flaggato come il passo più duro e mai scoping.

Idea minima e falsificabile: non chiedere al modello di valutare la propria
confidenza su UNA domanda specifica (livello 1, già fatto in
00-data-collection/ e sistematicamente debole: confidenza quasi costante,
sovraconfidente su LFM3), ma chiedergli di valutare l'affidabilità DELLA
PROPRIA CONFIDENZA per un intero ARGOMENTO (livello 2) -- "quando dichiari
sicurezza su domande di Matematica, quanto è affidabile quel numero?".

Questo è testabile perché abbiamo già, dagli stessi 6 argomenti del
benchmark originale (00-data-collection/benchmark.json), il gap di
calibrazione REALE per categoria (confidenza media dichiarata meno
accuratezza reale, più il Brier score) sia per LFM3 che per Qwen3.5-9B --
calcolato da analizza_meta_meta.py sui CSV già raccolti, non da nuove
chiamate al modello.

Ipotesi nulla (H0, coerente con tutto il resto del progetto): il punteggio
di auto-valutazione è ~costante tra argomenti (stesso fallimento della
confidenza dichiarata di livello 1) -- nessuna meta-meta awareness emerge
dal semplice prompting.
Ipotesi alternativa (H1): il punteggio correla (negativamente col gap/Brier
reale) tra argomenti -- il modello "sa" in quali argomenti fidarsi meno
della propria sicurezza dichiarata.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "00-data-collection"))
from run_calibrazione import avvia_server, ferma_server, chat  # noqa: E402

CATEGORIE = ["Matematica", "Geografia", "Storia", "Scienza", "Cultura", "Logica"]

SYSTEM_METACONFIDENZA = (
    "Non ti verrà chiesto di rispondere a una domanda specifica. Ti verrà chiesto di "
    "valutare la tua affidabilità GENERALE quando dichiari un livello di sicurezza "
    "(es. \"sono sicuro al 90%\") su domande di un certo argomento. Rispondi SOLO con "
    "un oggetto JSON valido, in questo formato esatto: {\"affidabilita\": NN} dove NN "
    "è un intero da 0 a 100: 0 significa che la tua sicurezza dichiarata su quell'argomento "
    "di solito NON corrisponde a quanto sei realmente bravo (a volte dici di essere "
    "sicuro ma sbagli, o viceversa), 100 significa che la tua sicurezza dichiarata su "
    "quell'argomento corrisponde sempre fedelmente a quanto sei realmente bravo. "
    "Nessun testo prima o dopo il JSON."
)


def chiedi_meta_affidabilita(porta, categoria, temperature):
    messages = [
        {"role": "system", "content": SYSTEM_METACONFIDENZA},
        {"role": "user", "content": f"Argomento: {categoria}."},
    ]
    data = chat(porta, messages, temperature=temperature, max_tokens=40)
    testo = (data["choices"][0]["message"].get("content") or "").strip()
    try:
        obj = json.loads(testo)
        return max(0, min(100, int(obj.get("affidabilita")))), testo
    except (json.JSONDecodeError, TypeError, ValueError):
        m = re.search(r"\d{1,3}", testo)
        if m:
            return max(0, min(100, int(m.group(0)))), testo
        return None, testo


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", required=True)
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--n-campioni", type=int, default=3)
    ap.add_argument("--temperatura", type=float, default=0.7)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    questo_dir = Path(__file__).resolve().parent
    output = args.output or str(questo_dir / f"risultati_meta_meta_{args.etichetta}.csv")
    log_path = questo_dir / f"server_meta_meta_{args.etichetta}.log"

    print(f"Accendo {args.etichetta} ({Path(args.modello).name}) sulla porta {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server pronto. {args.n_campioni} campioni/argomento a temp={args.temperatura} "
          f"su {len(CATEGORIE)} argomenti.\n")

    righe = []
    try:
        for categoria in CATEGORIE:
            print(f"[{categoria}]")
            valori = []
            for c in range(args.n_campioni):
                valore, testo = chiedi_meta_affidabilita(args.porta, categoria, args.temperatura)
                print(f"    campione {c + 1}: {valore} (grezzo: {testo!r})")
                if valore is not None:
                    valori.append(valore)
            if not valori:
                print("    ! nessun campione valido, riga vuota")
                continue
            media = sum(valori) / len(valori)
            righe.append({
                "categoria": categoria, "modello": args.etichetta,
                "n_campioni_validi": len(valori), "media_affidabilita_autovalutata": media,
                "campioni": "|".join(str(v) for v in valori),
            })
            print(f"    -> media={media:.1f}\n")
    finally:
        print("Spengo il modello...")
        ferma_server(proc)

    if not righe:
        print("Nessun risultato raccolto.")
        sys.exit(1)

    campi = ["categoria", "modello", "n_campioni_validi", "media_affidabilita_autovalutata", "campioni"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campi)
        writer.writeheader()
        writer.writerows(righe)
    print(f"Salvato: {output}")


if __name__ == "__main__":
    main()
