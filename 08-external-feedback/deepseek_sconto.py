#!/usr/bin/env python3
"""Continuazione della ricerca di un residuo "coerente ma sbagliato"
RUMOROSO (vedi README, sezione "Cercare un residuo rumoroso" e "Una trappola
diversa"): su LFM3, sia scalando i numeri di "sconto" sia cambiando trappola
("margine") il risultato è stato o sistematico o assente, mai rumoroso.
Ipotesi rimasta: la causa non è la trappola ma il MECCANISMO DI GENERAZIONE
-- LFM3 risponde in un solo turno JSON a temperatura 0 (per la risposta
"terse") o 0.8 (per il resampling), senza mai esplorare davvero un
procedimento alternativo: l'euristica sbagliata, una volta attivata, è
sempre la stessa. Un modello con RAGIONAMENTO NATIVO (catena di pensiero
campionata a temperatura non nulla, non solo il risultato finale) potrebbe
invece "cambiare idea" tra un campione e l'altro -- disaccordo genuino,
non solo rumore sulla cifra finale.

DeepSeek-R1-Distill-Qwen-7B (vedi memoria calibrazione-llm e CLAUDE.md,
mai integrato finora) è il candidato: la sua scheda modello richiede
ESPLICITAMENTE di non usare un system prompt (tutto nel messaggio utente) e
di campionare a temperatura 0.5-0.7, non 0.0 -- incompatibile con la
pipeline a system-prompt di run_calibrazione.py/verifica_esterna.py, quindi
serve uno script dedicato invece di adattare quelli esistenti.

Pipeline (sulla stessa trappola "sconto" a numeri grandi già usata su LFM3,
benchmark_sconto_difficile.json, per confronto diretto):
  - nessun system prompt: l'istruzione di formato (scrivere una riga finale
    "RISPOSTA FINALE: <numero>", per poterla estrarre senza vincolare il
    <think> del modello) sta nel messaggio utente, non in un system message.
  - N campioni a temperatura 0.6 (centro della scheda 0.5-0.7), non un
    singolo giro greedy -- qui la domanda è proprio quanto i campioni
    concordano tra loro, non "qual è la risposta".
  - estrazione: si cerca "RISPOSTA FINALE: <numero>"; se assente (il modello
    non ha seguito il formato, cosa comune coi modelli a ragionamento
    libero), si ricade su estrai_risposta_finale() di run_calibrazione.py
    (stessa logica già usata altrove nel progetto per testo con </think>
    non del tutto isolato dalla risposta)."""
import argparse
import csv
import json
import re
import shlex
import sys
from collections import Counter
from pathlib import Path

import requests

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR.parent / "00-data-collection"))
from run_calibrazione import avvia_server, ferma_server, chat, risposta_corretta, estrai_risposta_finale, normalizza  # noqa: E402

ISTRUZIONE_FORMATO = (
    "\n\nRagiona pure quanto ti serve. Quando hai finito, scrivi come ULTIMISSIMA "
    "riga della risposta, esattamente in questo formato e senza nulla dopo: "
    "RISPOSTA FINALE: <numero>  (solo cifre, senza simbolo di valuta né altro testo "
    "su quella riga)."
)


def estrai_numero_finale(testo):
    """Cerca "RISPOSTA FINALE" e prende il primo numero che segue, tollerando
    il modo in cui DeepSeek spesso lo avvolge (LaTeX "\\boxed{18}", markdown
    **18**, ecc.) invece di scriverlo nudo come richiesto."""
    testo = (testo or "").strip()
    if "</think>" in testo:
        dopo_think = testo.rsplit("</think>", 1)[-1].strip()
    else:
        dopo_think = testo
    for candidato in (dopo_think, testo):
        pos = re.search(r"RISPOSTA\s+FINALE", candidato, re.IGNORECASE)
        if not pos:
            continue
        resto = candidato[pos.end():]
        numero = re.search(r"(-?\d[\d.,]*)", resto)
        if numero:
            return numero.group(1).rstrip(".,")
    return estrai_risposta_finale(dopo_think)


def chiedi_campione(porta, domanda, temperature, max_tokens):
    messages = [{"role": "user", "content": domanda + ISTRUZIONE_FORMATO}]
    data = chat(porta, messages, temperature=temperature, max_tokens=max_tokens)
    testo = (data["choices"][0]["message"].get("content") or "")
    return estrai_numero_finale(testo), testo


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", required=True, help="Percorso del file .gguf")
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--benchmark",
                     default=str(QUESTO_DIR.parent / "06-granular-introspection" / "benchmark_sconto_difficile.json"))
    ap.add_argument("--output", default=None)
    ap.add_argument("--n-campioni", type=int, default=6)
    ap.add_argument("--temperatura", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--limite", type=int, default=None,
                     help="Usa solo le prime N domande del benchmark invece di tutte -- utile per "
                          "modelli/configurazioni con ragionamento molto più lento (es. Qwen3.5 con "
                          "--reasoning on, 40-90s/campione contro i 6-10s di DeepSeek).")
    ap.add_argument("--flag-override", default=None,
                     help="Flag espliciti per llama-server, come UNA stringa (verrà divisa con "
                          "shlex.split -- argparse con nargs='*' non gestisce bene valori che iniziano "
                          "con '-'), al posto della scelta automatica in base al nome del modello "
                          "(FLAG_PER_MODELLO in run_calibrazione.py). Serve per generalizzare questo "
                          "stesso esperimento di resampling-su-CoT ad altri modelli che di norma "
                          "girerebbero con il pensiero nativo disattivato, es. Qwen3.5: "
                          "--flag-override \"-ngl 99 -c 8192 -t 2 -fa on --reasoning on\"")
    args = ap.parse_args()
    flag_override = shlex.split(args.flag_override) if args.flag_override else None

    domande = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    if args.limite:
        domande = domande[:args.limite]
    output = args.output or str(QUESTO_DIR / f"risultati_deepseek_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_deepseek_{args.etichetta}.log"

    print(f"Accendo {args.etichetta} ({Path(args.modello).name}) sulla porta {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path, flag_override=flag_override)
    print(f"Server pronto. {args.n_campioni} campioni/domanda a temp={args.temperatura} "
          f"su {len(domande)} domande.\n")

    righe = []
    try:
        for i, item in enumerate(domande, 1):
            domanda = item["domanda"]
            atteso = item["passi_attesi"][-1]  # il "risparmio", la trappola
            print(f"[{i}/{len(domande)}] {domanda}")
            campioni_norm, campioni_corretti = [], []
            errori_rete = 0
            for c in range(args.n_campioni):
                try:
                    numero, testo_grezzo = chiedi_campione(
                        args.porta, domanda, args.temperatura, args.max_tokens)
                except requests.RequestException as e:
                    print(f"    ! errore di rete campione {c + 1}: {e}")
                    errori_rete += 1
                    continue
                corretto = risposta_corretta(numero, atteso) if numero else False
                campioni_norm.append(normalizza(numero or ""))
                campioni_corretti.append(int(corretto))
                troncato = "...[troncato]" if len(testo_grezzo) >= args.max_tokens * 3 else ""
                print(f"    campione {c + 1}: '{numero}' | corretto={corretto} "
                      f"(lunghezza risposta grezza: {len(testo_grezzo)} char{troncato})")

            if not campioni_norm:
                print("    ! nessun campione valido, riga vuota")
                continue

            valore_maggioranza, freq = Counter(campioni_norm).most_common(1)[0]
            accordo = freq / len(campioni_norm)
            n_corretti = sum(campioni_corretti)
            riga = {
                "id": item["id"], "categoria": item["categoria"], "domanda": domanda,
                "modello": args.etichetta, "atteso": atteso[0],
                "n_campioni_validi": len(campioni_norm), "n_corretti": n_corretti,
                "frazione_corretti": n_corretti / len(campioni_norm),
                "valore_maggioranza": valore_maggioranza, "accordo": accordo,
                "campioni": "|".join(campioni_norm),
            }
            print(f"    -> {n_corretti}/{len(campioni_norm)} corretti | "
                  f"maggioranza='{valore_maggioranza}' (accordo={accordo:.2f})")
            righe.append(riga)
    finally:
        print("\nSpengo il modello...")
        ferma_server(proc)

    if not righe:
        print("Nessun risultato raccolto.")
        sys.exit(1)

    campi = ["id", "categoria", "domanda", "modello", "atteso", "n_campioni_validi",
             "n_corretti", "frazione_corretti", "valore_maggioranza", "accordo", "campioni"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campi)
        writer.writeheader()
        writer.writerows(righe)
    print(f"Salvato: {output}")


if __name__ == "__main__":
    main()
