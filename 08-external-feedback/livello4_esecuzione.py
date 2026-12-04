#!/usr/bin/env python3
"""Ripete la scomposizione a 4 livelli di 08-external-feedback/ (vedi README,
sezione "Isolamento dell'effetto format forcing vs verifica esterna") su un
compito più difficile (benchmark_livello4.json: moltiplicazioni 3x2 cifre,
pura esecuzione, nessuna trappola concettuale), per vedere se restano errori
anche su un modello medio/forte una volta che l'espressione viene chiesta.

Livelli misurati sulla stessa domanda, nello stesso run (3 chiamate/domanda,
un solo avvio di llama-server):
  0. risposta globale non strutturata (SYSTEM_TERSE di run_calibrazione.py),
     gradata sul passo finale.
  1. JSON a 2 passi, solo "risultato" per passo (SYSTEM_GRANULARE di
     run_introspezione.py) -- nessuna espressione chiesta.
  2. JSON a 2 passi + "espressione", ma si usa comunque il "risultato"
     dichiarato dal modello (SYSTEM_GRANULARE_ESPR di verifica_esterna.py) --
     la stessa chiamata produce anche il livello 3.
  3. come il 2, ma con la correzione esterna (Python ricalcola l'espressione
     con l'AST sicuro di verifica_esterna.py e sovrascrive se incoerente) E
     con la propagazione del valore CORRETTO del passo 1 nell'espressione
     del passo 2 quando il passo 1 era stato a sua volta corretto (stessa
     idea già validata per la Logica, "giorni", in verifica_esterna_logica.py
     -- qui per la prima volta applicata a Matematica, vedi README sezione
     "Livello 4" e propaga_livello4.py per l'analisi che l'ha motivata) E,
     quando il valore del passo 1 non appare affatto nell'espressione del
     passo 2 (il modello ha omesso un'intera operazione, non solo ricopiato
     male un numero), con un'euristica aggiuntiva ("ancora quantità grezza",
     vedi ancora_quantita_livello4.py): se nell'espressione compare, come
     termine isolato non moltiplicato, UN SOLO numero tra quelli citati
     nella domanda (diverso dal valore del passo 1), si prova a sostituirlo
     con quello. Se i candidati sono più di uno (ambiguo) non si tocca nulla
     -- meglio lasciare un errore noto che indovinare.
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
    """Se il passo 1 NON era coerente (il modello aveva dichiarato un
    risultato diverso dalla propria espressione), sostituisce nell'espressione
    del passo 2 il valore DICHIARATO del passo 1 (se ci appare come numero
    intero, non come sottostringa di un numero più lungo) con quello
    CORRETTO. Non tocca nulla se il passo 1 era già coerente -- il booleano va
    passato esplicitamente (non ricavato confrontando stringa vs numero, che
    sarebbe sempre diverso per tipo anche a parità di valore)."""
    if passo1_era_coerente:
        return espressione_passo2, False
    pattern = r"(?<!\d)" + re.escape(str(risultato_dichiarato_passo1)) + r"(?!\d)"
    nuova, n = re.subn(pattern, str(valore_corretto_passo1), espressione_passo2)
    return nuova, n > 0


def numeri_grezzi_domanda(domanda):
    return {int(n) for n in re.findall(r"\d+", domanda)}


def termini_additivi_isolati(espressione):
    """I numeri che compaiono come termine autonomo (non moltiplicato) a
    livello Add/Sub di primo livello nell'espressione."""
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
    """Se il valore del passo 1 non appare affatto nell'espressione del
    passo 2 (niente da propagare, il modello ha omesso un'intera operazione)
    e tra i termini isolati (non moltiplicati) dell'espressione ce n'è
    esattamente UNO che coincide con un numero citato nella domanda (diverso
    dal valore del passo 1), si sostituisce con quello -- è il candidato più
    plausibile per "quantità grezza usata al posto del risultato del passo
    1". Se i candidati sono 0 o più di uno, non si tocca nulla."""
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
    ap.add_argument("--modello", required=True, help="Percorso del file .gguf")
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--benchmark", default=str(QUESTO_DIR / "benchmark_livello4.json"))
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    import json
    domande = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    output = args.output or str(QUESTO_DIR / f"risultati_livello4_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_livello4_{args.etichetta}.log"

    print(f"Accendo {args.etichetta} ({Path(args.modello).name}) sulla porta {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server pronto. Livello 4 su {len(domande)} domande.\n")

    righe = []
    try:
        for i, item in enumerate(domande, 1):
            domanda = item["domanda"]
            passi_attesi = item["passi_attesi"]
            print(f"[{i}/{len(domande)}] {domanda}")
            riga = {"id": item["id"], "categoria": item["categoria"], "domanda": domanda,
                    "modello": args.etichetta}

            # Livello 0: risposta libera non strutturata, gradata sul passo finale.
            try:
                testo0, _ = chiedi_risposta_terse(args.porta, domanda, temperature=0.0, logprobs=False)
                risposta0 = estrai_risposta_finale(testo0)
                corretto0 = risposta_corretta(risposta0, passi_attesi[-1])
            except requests.RequestException as e:
                print(f"    ! errore di rete (livello 0), salto questa domanda: {e}")
                continue
            riga["livello0_risposta"] = risposta0
            riga["livello0_corretto"] = int(corretto0)

            # Livello 1: JSON a 2 passi, solo risultato (nessuna espressione).
            try:
                passi1 = chiedi_granulare(args.porta, domanda, n_passi=2)
            except requests.RequestException as e:
                print(f"    ! errore di rete (livello 1), salto questa domanda: {e}")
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

            # Livelli 2 e 3: JSON a 2 passi + espressione; livello 2 usa il
            # risultato dichiarato tal quale, livello 3 lo corregge se Python
            # trova un'incoerenza tra "espressione" e "risultato".
            try:
                passi23 = chiedi_granulare_espr(args.porta, domanda, n_passi=2)
            except requests.RequestException as e:
                print(f"    ! errore di rete (livelli 2/3), salto questa domanda: {e}")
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

            print(f"    liv0='{risposta0}'({int(corretto0)}) "
                  f"liv1_p2='{riga.get('livello1_passo2_risultato')}'({riga.get('livello1_passo2_corretto')}) "
                  f"liv2_p2='{riga.get('passo2_risultato')}'({riga.get('passo2_livello2_corretto')}) "
                  f"liv3_p2={riga.get('passo2_livello3_corretto')} "
                  f"(espr='{riga.get('passo2_espressione')}' -> {riga.get('passo2_valore_calcolato')})")
            righe.append(riga)
    finally:
        print("\nSpengo il modello...")
        ferma_server(proc)

    if not righe:
        print("Nessun risultato raccolto.")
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
    print(f"Salvato: {output}")


if __name__ == "__main__":
    main()
