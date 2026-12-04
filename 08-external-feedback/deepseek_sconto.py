#!/usr/bin/env python3
"""Continuation of the search for a NOISY "coherent but wrong" residual
(see README, "Hunting for a noisy residual" and "A different trap"
sections): on LFM3, both scaling up "sconto"'s numbers and switching
trap ("margine") gave a result that was either systematic or absent,
never noisy. Remaining hypothesis: the cause isn't the trap but the
GENERATION MECHANISM -- LFM3 answers in a single JSON turn at
temperature 0 (for the "terse" answer) or 0.8 (for resampling), never
really exploring an alternative procedure: the wrong heuristic, once
triggered, is always the same. A model with NATIVE REASONING (a chain
of thought sampled at non-zero temperature, not just the final result)
might instead "change its mind" between samples -- genuine
disagreement, not just noise on the final digit.

DeepSeek-R1-Distill-Qwen-7B (see the calibrazione-llm memory and
CLAUDE.md, never integrated until now) is the candidate: its model
card EXPLICITLY requires no system prompt (everything in the user
message) and sampling at temperature 0.5-0.7, not 0.0 -- incompatible
with run_calibrazione.py/verifica_esterna.py's system-prompt pipeline,
so a dedicated script is needed instead of adapting the existing ones.

Pipeline (on the same big-number "sconto" trap already used on LFM3,
benchmark_sconto_difficile.json, for a direct comparison):
  - no system prompt: the format instruction (write a final line
    "RISPOSTA FINALE: <number>", so it can be extracted without
    constraining the model's <think>) lives in the user message, not
    in a system message.
  - N samples at temperature 0.6 (the center of the 0.5-0.7 card), not
    a single greedy pass -- here the question is exactly how much the
    samples agree with each other, not "what is the answer".
  - extraction: looks for "RISPOSTA FINALE: <number>"; if absent (the
    model didn't follow the format, common with free-reasoning
    models), falls back to run_calibrazione.py's
    estrai_risposta_finale() (the same logic already used elsewhere in
    the project for text where </think> isn't fully isolated from the
    answer)."""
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
    """Looks for "RISPOSTA FINALE" and takes the first number that
    follows, tolerating the way DeepSeek often wraps it (LaTeX
    "\\boxed{18}", markdown **18**, etc.) instead of writing it bare as
    requested."""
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
    ap.add_argument("--modello", required=True, help="Path to the .gguf file")
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--benchmark",
                     default=str(QUESTO_DIR.parent / "06-granular-introspection" / "benchmark_sconto_difficile.json"))
    ap.add_argument("--output", default=None)
    ap.add_argument("--n-campioni", type=int, default=6)
    ap.add_argument("--temperatura", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--limite", type=int, default=None,
                     help="Use only the first N benchmark questions instead of all of them -- useful "
                          "for models/configs with much slower reasoning (e.g. Qwen3.5 with "
                          "--reasoning on, 40-90s/sample vs. DeepSeek's 6-10s).")
    ap.add_argument("--flag-override", default=None,
                     help="Explicit flags for llama-server, as ONE string (will be split with "
                          "shlex.split -- argparse with nargs='*' doesn't handle values starting "
                          "with '-' well), in place of the automatic choice based on the model's "
                          "name (FLAG_PER_MODELLO in run_calibrazione.py). Used to generalize this "
                          "same resampling-on-CoT experiment to other models that would normally "
                          "run with native reasoning disabled, e.g. Qwen3.5: "
                          "--flag-override \"-ngl 99 -c 8192 -t 2 -fa on --reasoning on\"")
    args = ap.parse_args()
    flag_override = shlex.split(args.flag_override) if args.flag_override else None

    domande = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    if args.limite:
        domande = domande[:args.limite]
    output = args.output or str(QUESTO_DIR / f"risultati_deepseek_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_deepseek_{args.etichetta}.log"

    print(f"Starting {args.etichetta} ({Path(args.modello).name}) on port {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path, flag_override=flag_override)
    print(f"Server ready. {args.n_campioni} samples/question at temp={args.temperatura} "
          f"over {len(domande)} questions.\n")

    righe = []
    try:
        for i, item in enumerate(domande, 1):
            domanda = item["domanda"]
            atteso = item["passi_attesi"][-1]  # the "savings", the trap
            print(f"[{i}/{len(domande)}] {domanda}")
            campioni_norm, campioni_corretti = [], []
            errori_rete = 0
            for c in range(args.n_campioni):
                try:
                    numero, testo_grezzo = chiedi_campione(
                        args.porta, domanda, args.temperatura, args.max_tokens)
                except requests.RequestException as e:
                    print(f"    ! network error on sample {c + 1}: {e}")
                    errori_rete += 1
                    continue
                corretto = risposta_corretta(numero, atteso) if numero else False
                campioni_norm.append(normalizza(numero or ""))
                campioni_corretti.append(int(corretto))
                troncato = "...[truncated]" if len(testo_grezzo) >= args.max_tokens * 3 else ""
                print(f"    sample {c + 1}: '{numero}' | correct={corretto} "
                      f"(raw answer length: {len(testo_grezzo)} chars{troncato})")

            if not campioni_norm:
                print("    ! no valid samples, empty row")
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
            print(f"    -> {n_corretti}/{len(campioni_norm)} correct | "
                  f"majority='{valore_maggioranza}' (agreement={accordo:.2f})")
            righe.append(riga)
    finally:
        print("\nShutting down the model...")
        ferma_server(proc)

    if not righe:
        print("No results collected.")
        sys.exit(1)

    campi = ["id", "categoria", "domanda", "modello", "atteso", "n_campioni_validi",
             "n_corretti", "frazione_corretti", "valore_maggioranza", "accordo", "campioni"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campi)
        writer.writeheader()
        writer.writerows(righe)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
