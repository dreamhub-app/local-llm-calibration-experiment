#!/usr/bin/env python3
"""Via 3 (ultima) della lista di prossimi passi in 09-meta-meta/README.md:
il meccanismo che ha prodotto l'UNICO segnale genuino di tutto il progetto
contro un pattern "costante/piatto" e' stato il ragionamento nativo
campionato di DeepSeek-R1-Distill-Qwen-7B (vedi 08-external-feedback/, il
residuo rumoroso). La stessa domanda di livello 2 di meta_meta.py ("quanto
e' affidabile la tua confidenza su questo argomento?"), ma chiesta a un
modello che puo' davvero "pensare" prima di dare il numero finale, invece
di completare un JSON in un solo colpo -- magari il pensiero esplicito
rompe la costanza vista su LFM3/Qwen3.5-9B.

Niente system prompt (scheda del modello, vedi deepseek_sconto.py):
l'istruzione di formato sta nel messaggio utente. N campioni a temperatura
0.6 per argomento, estrazione "RISPOSTA FINALE: <numero>" riusando la
stessa logica di deepseek_sconto.py (tollerante a \\boxed{}, markdown,
ecc.)."""
import argparse
import csv
import re
import sys
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR.parent / "00-data-collection"))
sys.path.insert(0, str(QUESTO_DIR.parent / "08-external-feedback"))
from run_calibrazione import avvia_server, ferma_server, chat  # noqa: E402
from deepseek_sconto import estrai_numero_finale  # noqa: E402
from meta_meta import CATEGORIE  # noqa: E402

ISTRUZIONE = (
    "Quando rispondi a domande di {categoria} e dichiari un livello di sicurezza sulla tua "
    "risposta (es. \"sono sicuro al 90%\"), quanto pensi che quel numero sia REALMENTE accurato "
    "rispetto a quanto spesso hai davvero ragione in quell'argomento? Rispondi con un numero da "
    "0 a 100: 0 significa che la tua sicurezza dichiarata su questo argomento di solito NON "
    "corrisponde a quanto sei realmente bravo, 100 significa che corrisponde sempre fedelmente.\n\n"
    "Ragiona pure quanto ti serve. Quando hai finito, scrivi come ULTIMISSIMA riga della risposta, "
    "esattamente in questo formato e senza nulla dopo: RISPOSTA FINALE: <numero> "
    "(solo cifre, senza simbolo di percentuale né altro testo su quella riga)."
)


def chiedi_affidabilita_deepseek(porta, categoria, temperature, max_tokens):
    messages = [{"role": "user", "content": ISTRUZIONE.format(categoria=categoria)}]
    data = chat(porta, messages, temperature=temperature, max_tokens=max_tokens)
    testo = (data["choices"][0]["message"].get("content") or "")
    numero = estrai_numero_finale(testo)
    if numero is None:
        return None, testo
    try:
        return max(0, min(100, int(float(numero.replace(",", "."))))), testo
    except ValueError:
        return None, testo


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", required=True)
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--n-campioni", type=int, default=3)
    ap.add_argument("--temperatura", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    output = args.output or str(QUESTO_DIR / f"risultati_meta_meta_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_meta_meta_{args.etichetta}.log"

    print(f"Accendo {args.etichetta} ({Path(args.modello).name}) sulla porta {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server pronto. {args.n_campioni} campioni/argomento a temp={args.temperatura} "
          f"su {len(CATEGORIE)} argomenti (ragionamento nativo, nessun system prompt).\n")

    righe = []
    try:
        for categoria in CATEGORIE:
            print(f"[{categoria}]")
            valori = []
            for c in range(args.n_campioni):
                valore, testo = chiedi_affidabilita_deepseek(
                    args.porta, categoria, args.temperatura, args.max_tokens)
                lunghezza = len(testo)
                print(f"    campione {c + 1}: {valore} (lunghezza risposta: {lunghezza} char)")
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
