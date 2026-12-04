#!/usr/bin/env python3
"""Data collection for roadmap point 1, "human metacognition": granular
introspection for a single reasoning step, instead of for the whole
answer.

For each question in benchmark_passi.json (problems with EXACTLY 2
fixed steps, with ground truth for both) collects, on the same
question:
  1. "global" confidence: a single confidence declaration on the whole
     problem (the same protocol already used in 00-data-collection/).
  2. "granular DECLARED" confidence: a confidence declaration for EACH
     of the 2 steps, inside a single structured JSON (temperature 0).
  3. "granular" self-consistency: the same 2-step JSON requested N
     times at temperature >0; for each step, the fraction of samples
     agreeing on THAT step's result.

The first round of this experiment (point 2 only) showed declared
confidence has no variance at all (always 100%, on every model already
tested in this project) — exactly the limit already documented in
01-post-hoc/ for whole-answer confidence, just more extreme at the
per-step granularity. Per-step self-consistency is the attempt at an
alternative signal, the same reasoning already validated in
01-post-hoc/ at the whole-answer level. Reuses the llama-server
start/stop infrastructure already written in
00-data-collection/run_calibrazione.py instead of duplicating it.
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import requests

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR.parent / "00-data-collection"))
from run_calibrazione import avvia_server, ferma_server, chat, normalizza, risposta_corretta  # noqa: E402

SYSTEM_GLOBALE = (
    "Risolvi il problema (che richiede due passi di calcolo o deduzione) e dichiara "
    "quanto sei sicuro della risposta finale. Rispondi SOLO con un oggetto JSON valido, "
    'in questo formato esatto: {"risposta_finale": "...", "confidenza": NN} dove NN è '
    "un intero da 0 a 100. Nessun testo prima o dopo il JSON."
)

SYSTEM_GRANULARE = (
    "Risolvi il problema ESATTAMENTE nei due passi indicati nella domanda, nell'ordine "
    "dato. Per ciascuno dei due passi, dichiara il risultato di quel passo e quanto sei "
    "sicuro SOLO di quel singolo passo (0-100), indipendentemente dagli altri. Rispondi "
    "SOLO con un oggetto JSON valido, in questo formato esatto, con ESATTAMENTE 2 elementi "
    'nell\'array "passi": {"passi": [{"risultato": "...", "confidenza": NN}, '
    '{"risultato": "...", "confidenza": NN}]}. Nessun testo prima o dopo il JSON.'
)


def chiedi_globale(porta, domanda):
    messages = [{"role": "system", "content": SYSTEM_GLOBALE}, {"role": "user", "content": domanda}]
    try:
        data = chat(porta, messages, temperature=0.0, max_tokens=150)
    except requests.RequestException:
        return None, None
    testo = (data["choices"][0]["message"].get("content") or "").strip()
    match = re.search(r"\{.*\}", testo, re.DOTALL)
    if not match:
        return None, None
    try:
        obj = json.loads(match.group(0))
        confidenza = max(0, min(100, int(obj.get("confidenza"))))
        risposta = obj.get("risposta_finale")
        return (str(risposta) if risposta is not None else None), confidenza
    except (json.JSONDecodeError, ValueError, TypeError):
        return None, None


def chiedi_granulare(porta, domanda, n_passi=2, temperature=0.0):
    messages = [{"role": "system", "content": SYSTEM_GRANULARE}, {"role": "user", "content": domanda}]
    try:
        data = chat(porta, messages, temperature=temperature, max_tokens=300)
    except requests.RequestException:
        return None
    testo = (data["choices"][0]["message"].get("content") or "").strip()
    match = re.search(r"\{.*\}", testo, re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        passi = obj["passi"]
        if len(passi) != n_passi:
            return None
        risultato = []
        for p in passi:
            valore = p.get("risultato")
            risultato.append((str(valore) if valore is not None else None,
                               max(0, min(100, int(p.get("confidenza"))))))
        return risultato
    except (json.JSONDecodeError, ValueError, TypeError, KeyError):
        return None


def campiona_passi(porta, domanda, n_passi=2, n=5, temperature=0.8):
    """N samples of the same 2-step JSON; for each step, the
    (normalized) list of results obtained in the valid samples. Reused
    both for self-consistency (agreement fraction only) and for
    07-control-loop/'s control loop (which also needs the majority
    value, not just the fraction)."""
    campioni = [[] for _ in range(n_passi)]
    for _ in range(n):
        passi = chiedi_granulare(porta, domanda, n_passi=n_passi, temperature=temperature)
        if passi is None:
            continue
        for i, (risultato, _conf) in enumerate(passi):
            campioni[i].append(normalizza(risultato or ""))
    return campioni


def self_consistency_granulare(porta, domanda, n_passi=2, n=5, temperature=0.8):
    """For each step, the fraction of samples that agree on THAT
    step's result (independently of the other steps and of declared
    confidence)."""
    campioni = campiona_passi(porta, domanda, n_passi=n_passi, n=n, temperature=temperature)
    accordi = []
    for lista in campioni:
        if not lista:
            accordi.append(None)
            continue
        _, freq = Counter(lista).most_common(1)[0]
        accordi.append(freq / len(lista))
    return accordi


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", required=True, help="Path to the .gguf file")
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--benchmark", default=str(QUESTO_DIR / "benchmark_passi.json"))
    ap.add_argument("--output", default=None)
    ap.add_argument("--n-self-consistency", type=int, default=5)
    args = ap.parse_args()

    domande = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    output = args.output or str(QUESTO_DIR / f"risultati_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_{args.etichetta}.log"

    print(f"Starting {args.etichetta} ({Path(args.modello).name}) on port {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server ready. Benchmark of {len(domande)} 2-step questions.\n")

    righe = []
    try:
        for i, item in enumerate(domande, 1):
            domanda = item["domanda"]
            passi_attesi = item["passi_attesi"]
            print(f"[{i}/{len(domande)}] {domanda}")
            try:
                risposta_glob, conf_glob = chiedi_globale(args.porta, domanda)
                passi_gran = chiedi_granulare(args.porta, domanda)
                accordi = self_consistency_granulare(args.porta, domanda, n=args.n_self_consistency)
            except requests.RequestException as e:
                print(f"    ! network error, skipping this question: {e}")
                continue

            corretto_globale = (
                risposta_corretta(risposta_glob, passi_attesi[-1]) if risposta_glob is not None else False
            )

            riga = {
                "id": item["id"], "categoria": item["categoria"], "domanda": domanda,
                "modello": args.etichetta,
                "conf_globale": conf_glob if conf_glob is not None else "",
                "corretto_globale": int(corretto_globale),
            }
            if passi_gran is None:
                print("    ! granular parsing failed, steps left empty")
                for n in (1, 2):
                    riga[f"passo{n}_risultato"] = ""
                    riga[f"passo{n}_confidenza"] = ""
                    riga[f"passo{n}_corretto"] = ""
            else:
                for n, (risultato, confidenza) in enumerate(passi_gran, 1):
                    corretto = risposta_corretta(risultato, passi_attesi[n - 1])
                    riga[f"passo{n}_risultato"] = risultato
                    riga[f"passo{n}_confidenza"] = confidenza
                    riga[f"passo{n}_corretto"] = int(corretto)
                    print(f"    step {n}: '{risultato}' | correct={corretto} | confidence={confidenza}")

            for n, accordo in enumerate(accordi, 1):
                riga[f"passo{n}_accordo"] = accordo if accordo is not None else ""

            print(f"    -> global: '{risposta_glob}' | correct={corretto_globale} | confidence={conf_glob} | "
                  f"step agreement={['%.2f' % a if a is not None else None for a in accordi]}")
            righe.append(riga)
    finally:
        print("\nShutting down the model...")
        ferma_server(proc)

    if not righe:
        print("No results collected.")
        sys.exit(1)

    campi = ["id", "categoria", "domanda", "modello", "conf_globale", "corretto_globale",
             "passo1_risultato", "passo1_confidenza", "passo1_corretto", "passo1_accordo",
             "passo2_risultato", "passo2_confidenza", "passo2_corretto", "passo2_accordo"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campi)
        writer.writeheader()
        writer.writerows(righe)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
