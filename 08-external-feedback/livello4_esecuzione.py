#!/usr/bin/env python3
"""Repeats 08-external-feedback/'s 4-level decomposition (see README,
"Isolating the format-forcing effect from external verification"
section) on a harder task (benchmark_livello4.json: 3x2-digit
multiplications, pure execution, no conceptual trap), to see whether
errors remain even for a medium/strong model once the expression is
requested.

Levels measured on the same question, in the same run (3 calls/
question, a single llama-server startup):
  0. unstructured global answer (run_calibrazione.py's SYSTEM_TERSE),
     graded on the final step.
  1. 2-step JSON, only "risultato" per step (run_introspezione.py's
     SYSTEM_GRANULARE) -- no expression requested.
  2. 2-step JSON + "espressione", but still uses the "risultato"
     declared by the model (verifica_esterna.py's SYSTEM_GRANULARE_ESPR)
     -- the same call also produces level 3.
  3. like 2, but with the external correction (Python recomputes the
     expression with verifica_esterna.py's safe AST and overwrites if
     incoherent) AND with propagation of step 1's CORRECT value into
     step 2's expression when step 1 had itself been corrected (the
     same idea already validated for Logica, "giorni", in
     verifica_esterna_logica.py -- here applied to Matematica for the
     first time, see README's "Level 4" section and
     propaga_livello4.py for the analysis that motivated it) AND, when
     step 1's value doesn't appear at all in step 2's expression (the
     model omitted an entire operation, not just miscopied a number),
     with an additional heuristic ("raw-quantity anchor", see
     ancora_quantita_livello4.py): if the expression contains, as an
     isolated non-multiplied term, EXACTLY ONE number among those
     mentioned in the question (other than step 1's value), it's
     substituted. If there's more than one candidate (ambiguous),
     nothing is touched -- better to leave a known error than to guess.
"""
import argparse
import ast
import csv
import re
import sys
from pathlib import Path

import requests

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR.parent / "00-data-collection"))
sys.path.insert(0, str(QUESTO_DIR.parent / "06-granular-introspection"))
from run_calibrazione import (  # noqa: E402
    avvia_server, ferma_server, chat, risposta_corretta,
    chiedi_risposta_terse, estrai_risposta_finale, normalizza,
)
from run_introspezione import chiedi_granulare  # noqa: E402
from verifica_esterna import chiedi_granulare_espr, valuta_espressione, numero_quasi_uguale  # noqa: E402


def propaga_valore_passo1(espressione_passo2, risultato_dichiarato_passo1, valore_corretto_passo1, passo1_era_coerente):
    """If step 1 was NOT coherent (the model had declared a result
    different from its own expression), substitutes step 1's DECLARED
    value inside step 2's expression (if it appears there as a whole
    number, not as a substring of a longer number) with the CORRECT
    one. Touches nothing if step 1 was already coherent -- the boolean
    must be passed explicitly (not derived by comparing a string to a
    number, which would always differ by type even at equal value)."""
    if passo1_era_coerente:
        return espressione_passo2, False
    pattern = r"(?<!\d)" + re.escape(str(risultato_dichiarato_passo1)) + r"(?!\d)"
    nuova, n = re.subn(pattern, str(valore_corretto_passo1), espressione_passo2)
    return nuova, n > 0


def numeri_grezzi_domanda(domanda):
    return {int(n) for n in re.findall(r"\d+", domanda)}


def termini_additivi_isolati(espressione):
    """The numbers that appear as a standalone (non-multiplied) term
    at the top-level Add/Sub level of the expression."""
    try:
        albero = ast.parse(espressione, mode="eval").body
    except SyntaxError:
        return []
    isolati = []

    def visita(nodo):
        if isinstance(nodo, ast.BinOp) and isinstance(nodo.op, (ast.Add, ast.Sub)):
            visita(nodo.left)
            visita(nodo.right)
        elif isinstance(nodo, ast.Constant) and isinstance(nodo.value, (int, float)):
            isolati.append(nodo.value)

    visita(albero)
    return isolati


def ancora_quantita_grezza(espressione_passo2, valore_corretto_passo1, domanda):
    """If step 1's value doesn't appear at all in step 2's expression
    (nothing to propagate, the model omitted an entire operation) and
    among the expression's isolated (non-multiplied) terms there is
    exactly ONE that matches a number mentioned in the question (other
    than step 1's value), it's substituted with that -- the most
    plausible candidate for "a raw quantity used in place of step 1's
    result". If there are 0 or more than one candidates, nothing is
    touched."""
    if valore_corretto_passo1 is None:
        return espressione_passo2, False
    pattern_p1 = r"(?<!\d)" + re.escape(str(valore_corretto_passo1)) + r"(?!\d)"
    if re.search(pattern_p1, espressione_passo2):
        return espressione_passo2, False
    numeri_domanda = numeri_grezzi_domanda(domanda)
    candidati = [n for n in termini_additivi_isolati(espressione_passo2)
                 if n in numeri_domanda and n != valore_corretto_passo1]
    if len(candidati) != 1:
        return espressione_passo2, False
    pattern = r"(?<!\d)" + re.escape(str(candidati[0])) + r"(?!\d)"
    nuova, n = re.subn(pattern, str(valore_corretto_passo1), espressione_passo2, count=1)
    return nuova, n > 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", required=True, help="Path to the .gguf file")
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--benchmark", default=str(QUESTO_DIR / "benchmark_livello4.json"))
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    import json
    domande = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    output = args.output or str(QUESTO_DIR / f"risultati_livello4_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_livello4_{args.etichetta}.log"

    print(f"Starting {args.etichetta} ({Path(args.modello).name}) on port {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server ready. Level 4 on {len(domande)} questions.\n")

    righe = []
    try:
        for i, item in enumerate(domande, 1):
            domanda = item["domanda"]
            passi_attesi = item["passi_attesi"]
            print(f"[{i}/{len(domande)}] {domanda}")
            riga = {"id": item["id"], "categoria": item["categoria"], "domanda": domanda,
                    "modello": args.etichetta}

            # Level 0: free unstructured answer, graded on the final step.
            try:
                testo0, _ = chiedi_risposta_terse(args.porta, domanda, temperature=0.0, logprobs=False)
                risposta0 = estrai_risposta_finale(testo0)
                corretto0 = risposta_corretta(risposta0, passi_attesi[-1])
            except requests.RequestException as e:
                print(f"    ! network error (level 0), skipping this question: {e}")
                continue
            riga["livello0_risposta"] = risposta0
            riga["livello0_corretto"] = int(corretto0)

            # Level 1: 2-step JSON, result only (no expression).
            try:
                passi1 = chiedi_granulare(args.porta, domanda, n_passi=2)
            except requests.RequestException as e:
                print(f"    ! network error (level 1), skipping this question: {e}")
                continue
            if passi1 is None:
                for n in (1, 2):
                    riga[f"livello1_passo{n}_risultato"] = ""
                    riga[f"livello1_passo{n}_corretto"] = ""
            else:
                for n, (risultato, _conf) in enumerate(passi1, 1):
                    corretto = risposta_corretta(risultato, passi_attesi[n - 1]) if risultato else False
                    riga[f"livello1_passo{n}_risultato"] = risultato if risultato is not None else ""
                    riga[f"livello1_passo{n}_corretto"] = int(corretto)

            # Levels 2 and 3: 2-step JSON + expression; level 2 uses the
            # declared result as-is, level 3 corrects it if Python finds
            # an incoherence between "espressione" and "risultato".
            try:
                passi23 = chiedi_granulare_espr(args.porta, domanda, n_passi=2)
            except requests.RequestException as e:
                print(f"    ! network error (levels 2/3), skipping this question: {e}")
                continue
            if passi23 is None:
                for n in (1, 2):
                    for suffisso in ("risultato", "espressione", "valore_calcolato", "coerente",
                                     "livello2_corretto", "livello3_corretto"):
                        riga[f"passo{n}_{suffisso}"] = ""
            else:
                risultato_dichiarato_p1 = valore_calcolato_p1 = None
                coerente_p1 = True
                for n, (risultato, espressione, _conf) in enumerate(passi23, 1):
                    idx = n - 1
                    espressione_usata = espressione
                    propagato = ancorato = False
                    if n == 2 and espressione and risultato_dichiarato_p1 is not None and valore_calcolato_p1 is not None:
                        espressione_usata, propagato = propaga_valore_passo1(
                            espressione, risultato_dichiarato_p1, valore_calcolato_p1, coerente_p1)
                        espressione_usata, ancorato = ancora_quantita_grezza(
                            espressione_usata, valore_calcolato_p1, domanda)

                    valore_calcolato = valuta_espressione(espressione_usata)
                    coerente = (
                        valore_calcolato is not None and risultato is not None
                        and numero_quasi_uguale(valore_calcolato, risultato)
                    )
                    livello2_corretto = risposta_corretta(risultato, passi_attesi[idx]) if risultato else False
                    if not coerente and valore_calcolato is not None:
                        risultato_l3 = str(valore_calcolato)
                    else:
                        risultato_l3 = risultato
                    livello3_corretto = risposta_corretta(risultato_l3, passi_attesi[idx]) if risultato_l3 else False

                    nota = []
                    if propagato:
                        nota.append("propagato")
                    if ancorato:
                        nota.append("ancora")
                    riga[f"passo{n}_risultato"] = risultato if risultato is not None else ""
                    riga[f"passo{n}_espressione"] = (
                        f"{espressione} [{'+'.join(nota)}:{espressione_usata}]" if nota
                        else (espressione if espressione is not None else "")
                    )
                    riga[f"passo{n}_valore_calcolato"] = valore_calcolato if valore_calcolato is not None else ""
                    riga[f"passo{n}_coerente"] = int(coerente)
                    riga[f"passo{n}_livello2_corretto"] = int(livello2_corretto)
                    riga[f"passo{n}_livello3_corretto"] = int(livello3_corretto)

                    if n == 1:
                        risultato_dichiarato_p1 = risultato
                        valore_calcolato_p1 = valore_calcolato
                        coerente_p1 = coerente

            print(f"    lvl0='{risposta0}'({int(corretto0)}) "
                  f"lvl1_p2='{riga.get('livello1_passo2_risultato')}'({riga.get('livello1_passo2_corretto')}) "
                  f"lvl2_p2='{riga.get('passo2_risultato')}'({riga.get('passo2_livello2_corretto')}) "
                  f"lvl3_p2={riga.get('passo2_livello3_corretto')} "
                  f"(expr='{riga.get('passo2_espressione')}' -> {riga.get('passo2_valore_calcolato')})")
            righe.append(riga)
    finally:
        print("\nShutting down the model...")
        ferma_server(proc)

    if not righe:
        print("No results collected.")
        sys.exit(1)

    campi = ["id", "categoria", "domanda", "modello", "livello0_risposta", "livello0_corretto",
             "livello1_passo1_risultato", "livello1_passo1_corretto",
             "livello1_passo2_risultato", "livello1_passo2_corretto",
             "passo1_risultato", "passo1_espressione", "passo1_valore_calcolato", "passo1_coerente",
             "passo1_livello2_corretto", "passo1_livello3_corretto",
             "passo2_risultato", "passo2_espressione", "passo2_valore_calcolato", "passo2_coerente",
             "passo2_livello2_corretto", "passo2_livello3_corretto"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campi)
        writer.writeheader()
        writer.writerows(righe)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
