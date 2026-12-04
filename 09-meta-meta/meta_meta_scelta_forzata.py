#!/usr/bin/env python3
"""Path 2 of the next-steps list in 09-meta-meta/README.md: maybe an
absolute 0-100 scale compresses real differences that exist but are
small (the model might "know" it trusts one topic a bit more than
another, without that translating into different numbers on a 0-100
scale, where 85-95 are perceptually almost equivalent). A forced
two-way choice (which of the two do you trust more?) might reveal a
relative preference even when the absolute scale doesn't show one.

No calibration note injected here -- this is the "cold" test, the
same spirit as meta_meta.py but with a different question format, not
a repeat of the second round (meta_meta_con_memoria.py).

Method: for each of the 15 unordered pairs of the 6 topics, N samples
at temperature 0.7, alternating the A/B order per sample to dampen a
position bias. The model must answer with the exact name of one of the
two presented topics. Tabulates how often each topic "wins" out of all
comparisons it appears in, and compares the resulting ranking with the
real ranking by calibration gap (already computed in
analizza_meta_meta.py)."""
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
    return None, testo  # ambiguous or invalid


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", required=True)
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--n-campioni", type=int, default=4,
                     help="Must be EVEN to exactly balance the A/B order (half and half) -- "
                          "with the first round (3, odd) the topic listed first in the CATEGORIE "
                          "list got the privileged position 2 times out of 3 instead of 1.5, "
                          "confounding position bias with a real preference.")
    ap.add_argument("--temperatura", type=float, default=0.7)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    output = args.output or str(QUESTO_DIR / f"risultati_scelta_forzata_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_scelta_forzata_{args.etichetta}.log"

    coppie = list(itertools.combinations(CATEGORIE, 2))
    print(f"Starting {args.etichetta} ({Path(args.modello).name}) on port {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server ready. {args.n_campioni} samples/pair at temp={args.temperatura} "
          f"over {len(coppie)} pairs ({len(CATEGORIE)} topics).\n")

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
                # alternate presentation order to dampen a position bias
                # (requires an even n_campioni for an exact 50/50 balance)
                if c % 2 == 0:
                    primo, secondo = cat_a, cat_b
                else:
                    primo, secondo = cat_b, cat_a
                vincitore, testo = chiedi_scelta(args.porta, primo, secondo, args.temperatura)
                print(f"    sample {c + 1} ({primo} vs {secondo}): {vincitore!r} (raw: {testo!r})")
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
        print("Shutting down the model...")
        ferma_server(proc)

    if not righe:
        print("No results collected.")
        sys.exit(1)

    campi = ["argomento_a", "argomento_b", "modello", "n_campioni_validi",
             "vittorie_a", "vittorie_b", "scelte"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campi)
        writer.writeheader()
        writer.writerows(righe)
    print(f"Saved: {output}")

    print("\nRanking by win rate (over all valid comparisons the topic appears in):")
    for cat in CATEGORIE:
        n = confronti[cat]
        tasso = vittorie[cat] / n if n else float("nan")
        print(f"  {cat:12s} wins={vittorie[cat]:2d}/{n:2d}  rate={tasso:.2f}")

    tasso_primo = vittorie_primo / campioni_validi_totali if campioni_validi_totali else float("nan")
    print(f"\nPosition-bias diagnostic: the topic presented FIRST wins "
          f"{vittorie_primo}/{campioni_validi_totali} = {tasso_primo:.2f} of valid comparisons "
          f"(0.50 = no position bias; >0.50 = the model tends to pick whichever is listed first "
          f"regardless of the topic).")


if __name__ == "__main__":
    main()
