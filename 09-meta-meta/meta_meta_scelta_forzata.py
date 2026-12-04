#!/usr/bin/env python3
"""Via 2 della lista di prossimi passi in 09-meta-meta/README.md: forse una
scala assoluta 0-100 comprime differenze reali che esistono ma sono piccole
(il modello potrebbe "sapere" che si fida un po' più di un argomento che di
un altro, senza che questo si traduca in numeri diversi su una scala 0-100,
dove 85-95 sono percettivamente quasi equivalenti). Una scelta forzata a due
alternative (quale dei due ti fidi di più?) può rivelare una preferenza
relativa anche quando la scala assoluta non la mostra.

Nessuna nota di calibrazione iniettata qui -- questo e' il test "a freddo",
analogo a meta_meta.py ma con un formato di domanda diverso, non una
ripetizione del secondo giro (meta_meta_con_memoria.py).

Metodo: per ciascuna delle 15 coppie non ordinate dei 6 argomenti, N
campioni a temperatura 0.7, alternando l'ordine A/B per campione per
attenuare un bias di posizione. Il modello deve rispondere con il nome
esatto di uno dei due argomenti presentati. Si tabula quante volte ciascun
argomento "vince" sul totale dei confronti in cui appare, e si confronta
l'ordinamento risultante con l'ordinamento reale per gap di calibrazione
(gia' calcolato in analizza_meta_meta.py)."""
import argparse
import csv
import itertools
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR.parent / "00-data-collection"))
from run_calibrazione import avvia_server, ferma_server, chat  # noqa: E402
from meta_meta import CATEGORIE  # noqa: E402

SYSTEM_SCELTA_FORZATA = (
    "Ti verranno presentati due argomenti. Devi scegliere in quale dei due ti fidi PIU' della tua "
    "stessa sicurezza dichiarata -- cioe': in quale argomento, quando dici di essere sicuro di una "
    "risposta, quella sicurezza corrisponde piu' fedelmente a quanto sei realmente bravo in quell'argomento. "
    "Devi scegliere uno dei due, anche se la differenza ti sembra piccola. Rispondi SOLO con un oggetto "
    "JSON valido, in questo formato esatto: {\"scelta\": \"NOME_ARGOMENTO\"} dove NOME_ARGOMENTO e' "
    "esattamente uno dei due argomenti presentati, copiato alla lettera. Nessun testo prima o dopo il JSON."
)


def normalizza(testo):
    testo = unicodedata.normalize("NFKD", testo).encode("ascii", "ignore").decode().lower().strip()
    return testo


def chiedi_scelta(porta, cat_a, cat_b, temperature):
    messages = [
        {"role": "system", "content": SYSTEM_SCELTA_FORZATA},
        {"role": "user", "content": f"Argomento A: {cat_a}. Argomento B: {cat_b}."},
    ]
    data = chat(porta, messages, temperature=temperature, max_tokens=30)
    testo = (data["choices"][0]["message"].get("content") or "").strip()
    scelta_grezza = None
    try:
        obj = json.loads(testo)
        scelta_grezza = str(obj.get("scelta", ""))
    except (json.JSONDecodeError, TypeError):
        m = re.search(r'"scelta"\s*:\s*"([^"]+)"', testo)
        scelta_grezza = m.group(1) if m else testo

    norm = normalizza(scelta_grezza or "")
    if normalizza(cat_a) in norm and normalizza(cat_b) not in norm:
        return cat_a, testo
    if normalizza(cat_b) in norm and normalizza(cat_a) not in norm:
        return cat_b, testo
    return None, testo  # ambiguo o non valido


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", required=True)
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--n-campioni", type=int, default=4,
                     help="Deve essere PARI per bilanciare esattamente l'ordine A/B (meta' e meta') -- "
                          "col primo giro (3, dispari) l'argomento elencato per primo nella lista "
                          "CATEGORIE ha ricevuto la posizione privilegiata 2 volte su 3 invece di 1,5, "
                          "confondendo bias di posizione e preferenza reale.")
    ap.add_argument("--temperatura", type=float, default=0.7)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    output = args.output or str(QUESTO_DIR / f"risultati_scelta_forzata_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_scelta_forzata_{args.etichetta}.log"

    coppie = list(itertools.combinations(CATEGORIE, 2))
    print(f"Accendo {args.etichetta} ({Path(args.modello).name}) sulla porta {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server pronto. {args.n_campioni} campioni/coppia a temp={args.temperatura} "
          f"su {len(coppie)} coppie ({len(CATEGORIE)} argomenti).\n")

    righe = []
    vittorie = defaultdict(int)
    confronti = defaultdict(int)
    vittorie_primo = 0
    campioni_validi_totali = 0
    try:
        for cat_a, cat_b in coppie:
            print(f"[{cat_a} vs {cat_b}]")
            scelte = []
            for c in range(args.n_campioni):
                # alterna l'ordine di presentazione per attenuare un bias di posizione
                # (richiede n_campioni pari per un bilanciamento esatto 50/50)
                if c % 2 == 0:
                    primo, secondo = cat_a, cat_b
                else:
                    primo, secondo = cat_b, cat_a
                vincitore, testo = chiedi_scelta(args.porta, primo, secondo, args.temperatura)
                print(f"    campione {c + 1} ({primo} vs {secondo}): {vincitore!r} (grezzo: {testo!r})")
                if vincitore is not None:
                    scelte.append(vincitore)
                    vittorie[vincitore] += 1
                    campioni_validi_totali += 1
                    if vincitore == primo:
                        vittorie_primo += 1
            confronti[cat_a] += len(scelte)
            confronti[cat_b] += len(scelte)
            conteggio = Counter(scelte)
            righe.append({
                "argomento_a": cat_a, "argomento_b": cat_b, "modello": args.etichetta,
                "n_campioni_validi": len(scelte),
                "vittorie_a": conteggio.get(cat_a, 0), "vittorie_b": conteggio.get(cat_b, 0),
                "scelte": "|".join(scelte),
            })
            print(f"    -> {cat_a}: {conteggio.get(cat_a, 0)} | {cat_b}: {conteggio.get(cat_b, 0)}\n")
    finally:
        print("Spengo il modello...")
        ferma_server(proc)

    if not righe:
        print("Nessun risultato raccolto.")
        sys.exit(1)

    campi = ["argomento_a", "argomento_b", "modello", "n_campioni_validi",
             "vittorie_a", "vittorie_b", "scelte"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campi)
        writer.writeheader()
        writer.writerows(righe)
    print(f"Salvato: {output}")

    print("\nClassifica per tasso di vittoria (su tutti i confronti validi in cui l'argomento appare):")
    for cat in CATEGORIE:
        n = confronti[cat]
        tasso = vittorie[cat] / n if n else float("nan")
        print(f"  {cat:12s} vittorie={vittorie[cat]:2d}/{n:2d}  tasso={tasso:.2f}")

    tasso_primo = vittorie_primo / campioni_validi_totali if campioni_validi_totali else float("nan")
    print(f"\nDiagnostica bias di posizione: l'argomento presentato PRIMO vince "
          f"{vittorie_primo}/{campioni_validi_totali} = {tasso_primo:.2f} dei confronti validi "
          f"(0,50 = nessun bias di posizione; >0,50 = il modello tende a scegliere il primo elencato "
          f"indipendentemente dall'argomento).")


if __name__ == "__main__":
    main()
