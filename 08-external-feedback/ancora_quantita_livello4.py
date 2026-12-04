#!/usr/bin/env python3
"""POST-HOC analysis (no new model calls) trying a possible fix for
"type B" of the residual isolated in propaga_livello4.py: cases where
step 2 is incoherent not because a number was miscopied (type A, fixed
by propagation), but because the expression OMITS an entire operation
-- it uses a raw quantity from the problem (e.g. "222", the number of
lots) in place of the product already computed in step 1 (e.g.
"7326").

Idea: if step 1's CORRECT value doesn't appear anywhere in step 2's
expression, and instead one of the question's raw numbers (other than
step 1's value) appears there -- as an isolated, non-multiplied term --
it's plausible that number is a wrong surrogate for step 1's value.
It's substituted and re-evaluated as a trial.

Unlike propagation (type A, where the right value is known for certain
because it's the exact same number declared at step 1, just not
reported correctly), here it's a HEURISTIC: it assumes the model meant
to use step 1's result but wrote one of the question's raw inputs
instead. It therefore needs to be tested honestly for regressions on
ALL questions, not just the already-known residual cases.
"""
import ast
import csv
import json
import re
import sys
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR))
from verifica_esterna import valuta_espressione, numero_quasi_uguale  # noqa: E402

sys.path.insert(0, str(QUESTO_DIR.parent / "00-data-collection"))
from run_calibrazione import risposta_corretta  # noqa: E402


def numeri_grezzi_domanda(domanda):
    return {int(n) for n in re.findall(r"\d+", domanda)}


def termini_additivi_isolati(espressione):
    """The numbers that appear as a standalone (non-multiplied) term at
    the top-level Add/Sub level of the expression -- e.g. in
    "222+128*56" only 222 (128 and 56 are inside a multiplication)."""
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
        # a Mult/Div node at this level isn't an isolated term: ignored.

    visita(albero)
    return isolati


def prova_ancora_quantita(espressione, risultato_dichiarato, valore_corretto_p1, numeri_domanda):
    if valore_corretto_p1 is None:
        return espressione, False
    pattern_p1 = r"(?<!\d)" + re.escape(str(valore_corretto_p1)) + r"(?!\d)"
    if re.search(pattern_p1, espressione):
        return espressione, False  # step 1's value is already there, not "type B"

    isolati = termini_additivi_isolati(espressione)
    candidati = [n for n in isolati if n in numeri_domanda and n != valore_corretto_p1]
    if len(candidati) != 1:
        return espressione, False  # ambiguous or absent, don't touch anything

    candidato = candidati[0]
    pattern = r"(?<!\d)" + re.escape(str(candidato)) + r"(?!\d)"
    nuova, n = re.subn(pattern, str(valore_corretto_p1), espressione, count=1)
    return nuova, n > 0


def main():
    if len(sys.argv) != 2:
        print("usage: python3 ancora_quantita_livello4.py risultati_livello4_<etichetta>.csv")
        sys.exit(1)
    path = Path(sys.argv[1])
    bench = {x["id"]: x for x in json.loads(
        (QUESTO_DIR / "benchmark_livello4.json").read_text(encoding="utf-8"))}

    with open(path, encoding="utf-8") as f:
        righe = list(csv.DictReader(f))

    tot = liv3_ok = liv3c_ok = applicata = correzioni = regressioni = 0
    dettagli = []
    for r in righe:
        if r["passo2_risultato"] == "":
            continue
        tot += 1
        atteso_p2 = bench[r["id"]]["passi_attesi"][1]
        liv3_ok_riga = r["passo2_livello3_corretto"] == "1"
        liv3_ok += liv3_ok_riga

        numeri_domanda = numeri_grezzi_domanda(r["domanda"])
        valore_p1 = r["passo1_valore_calcolato"] or None
        # passo2_espressione may already contain propagation's (type A)
        # "[propagato:...]" annotation: work on the already-propagated version.
        espr_base = r["passo2_espressione"].split("[propagato:")[-1].rstrip("]") \
            if "[propagato:" in r["passo2_espressione"] else r["passo2_espressione"]

        nuova_espr, applicata_qui = prova_ancora_quantita(
            espr_base, r["passo2_risultato"], valore_p1, numeri_domanda)

        if applicata_qui:
            applicata += 1
            valore_nuovo = valuta_espressione(nuova_espr)
            coerente_nuova = (
                valore_nuovo is not None
                and numero_quasi_uguale(valore_nuovo, r["passo2_risultato"])
            )
            risultato_liv3c = str(valore_nuovo) if (not coerente_nuova and valore_nuovo is not None) else r["passo2_risultato"]
        else:
            risultato_liv3c = (
                r["passo2_valore_calcolato"]
                if r["passo2_coerente"] == "0" and r["passo2_valore_calcolato"]
                else r["passo2_risultato"]
            )

        liv3c_ok_riga = risposta_corretta(risultato_liv3c, atteso_p2) if risultato_liv3c else False
        liv3c_ok += liv3c_ok_riga
        if applicata_qui:
            dettagli.append((r["id"], espr_base, nuova_espr, liv3_ok_riga, liv3c_ok_riga))
        if not liv3_ok_riga and liv3c_ok_riga:
            correzioni += 1
        if liv3_ok_riga and not liv3c_ok_riga:
            regressioni += 1

    print(f"{path.name}: {tot} valid questions on step 2.\n")
    print(f"level 3 (external verification + propagation, if already applied): {liv3_ok}/{tot} = {liv3_ok/tot:.1%}")
    print(f"level 3c (+ raw-quantity anchor): {liv3c_ok}/{tot} = {liv3c_ok/tot:.1%}")
    print(f"heuristic applied in {applicata} cases ({correzioni} corrections, {regressioni} regressions)\n")
    for id_, prima, dopo, ok_prima, ok_dopo in dettagli:
        print(f"  {id_}: '{prima}' -> '{dopo}'  (lvl3 correct={int(ok_prima)} -> lvl3c correct={int(ok_dopo)})")


if __name__ == "__main__":
    main()
