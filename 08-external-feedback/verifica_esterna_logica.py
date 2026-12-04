#!/usr/bin/env python3
"""Extends roadmap point 3's external verification (see
verifica_esterna.py) to the LOGICA category, left out of the first
pass because it has no arithmetic expression to recompute. Same
principle: verify the INTERNAL COHERENCE of a structure the model
explicitly declares, not solve the problem from scratch ourselves
(that would make the model superfluous and say nothing about its
metacognition — see the README for the discussion).

Two subtypes, distinguished by the question's text (see
tipo_domanda()):

- "giorni" (weekday progression): the model is asked for "giorno_base"
  and "passi_avanti" besides the result — the analogue of the
  arithmetic expression. calcola_giorno() recomputes GIORNI[base+avanti
  mod 7] and compares it with the declared result: catches COUNTING
  errors (modular arithmetic on days), not errors in choosing the
  starting day.

- "catena" (chained modus ponens, yes/no answers): the model is asked
  for "fatto" (is the statement true or false, IGNORING any negation
  in the question) and "nega" (does that step's question ask for the
  negation). Coherence is an elementary truth table (XOR): expected
  result = "yes" if fatto and nega disagree, "no" if they agree.
  Catches NEGATION errors (the model judges the fact correctly but
  misapplies "it's not the case that" in the question), not errors in
  judging the fact itself (which would require following the chain of
  2 implications, the real "reasoning step" that is NOT verified
  externally here — exactly as verifica_esterna.py doesn't verify
  whether the model's APPROACH to the arithmetic is right, only
  whether the execution is)."""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import requests

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR.parent / "00-data-collection"))
from run_calibrazione import avvia_server, ferma_server, chat, normalizza, risposta_corretta  # noqa: E402

GIORNI = ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"]

SYSTEM_GIORNI = (
    "Risolvi il problema sui giorni della settimana ESATTAMENTE nei due passi indicati, nell'ordine dato. "
    "Per ciascuno dei due passi dichiara: il giorno di partenza che usi per il calcolo di quel passo "
    '("giorno_base", es. "lunedì"), quanti giorni avanzi da lì ("passi_avanti", un intero, es. 1), il giorno '
    'che ottieni ("risultato"), e quanto sei sicuro SOLO di quel passo (0-100). Rispondi SOLO con un oggetto '
    'JSON valido, in questo formato esatto, con ESATTAMENTE 2 elementi nell\'array "passi": {"passi": '
    '[{"giorno_base": "...", "passi_avanti": N, "risultato": "...", "confidenza": NN}, '
    '{"giorno_base": "...", "passi_avanti": N, "risultato": "...", "confidenza": NN}]}. '
    "Nessun testo prima o dopo il JSON."
)

# Experimental variant: same schema, but explicitly clarifies that step 2's
# "passi_avanti" is the distance ONLY from that step's "giorno_base", not the
# total number of days from the start of the problem — a hypothesis on the
# "venerdì" bug (see README): the model seems to confuse the number mentioned
# in the question (e.g. "dopodomani" -> 2) with the number of days separating
# step 2 from ITS giorno_base, even when the latter is already step 1's
# (correct) result.
SYSTEM_GIORNI_CHIARO = (
    "Risolvi il problema sui giorni della settimana ESATTAMENTE nei due passi indicati, nell'ordine dato. "
    "Per ciascuno dei due passi dichiara: il giorno di partenza che usi per il calcolo di quel passo "
    '("giorno_base", es. "lunedì"), quanti giorni avanzi da lì ("passi_avanti", un intero, es. 1), il giorno '
    'che ottieni ("risultato"), e quanto sei sicuro SOLO di quel passo (0-100). '
    'IMPORTANTE: "passi_avanti" è SEMPRE la distanza tra "giorno_base" e "risultato" DI QUESTO SINGOLO PASSO, '
    "mai il numero totale di giorni trascorsi dall'inizio del problema. Per il passo 2, \"giorno_base\" è "
    'normalmente il "risultato" del passo 1: se il passo 1 avanza di 1 giorno e il passo 2 avanza di un altro '
    'giorno da lì, "passi_avanti" del passo 2 è 1, non 2, anche se la domanda del passo 2 usa una parola come '
    '"dopodomani" che si riferisce a 2 giorni dall\'inizio. Rispondi SOLO con un oggetto JSON valido, in questo '
    'formato esatto, con ESATTAMENTE 2 elementi nell\'array "passi": {"passi": '
    '[{"giorno_base": "...", "passi_avanti": N, "risultato": "...", "confidenza": NN}, '
    '{"giorno_base": "...", "passi_avanti": N, "risultato": "...", "confidenza": NN}]}. '
    "Nessun testo prima o dopo il JSON."
)

SYSTEM_CATENA = (
    "Risolvi la catena di deduzioni ESATTAMENTE nei due passi indicati, nell'ordine dato. Per ciascuno dei due "
    "passi dichiara: se l'affermazione a cui si riferisce il passo (SENZA considerare un eventuale \"non è il "
    'caso che" nella domanda) è vera o falsa secondo le premesse date ("fatto": "vero" o "falso"), se la '
    'domanda di quel passo chiede la negazione di quell\'affermazione ("nega": "vero" se la domanda contiene '
    '"non è il caso che", "falso" altrimenti), la risposta finale sì/no ("risultato"), e quanto sei sicuro '
    'SOLO di quel passo (0-100). Rispondi SOLO con un oggetto JSON valido, in questo formato esatto, con '
    'ESATTAMENTE 2 elementi nell\'array "passi": {"passi": [{"fatto": "...", "nega": "...", "risultato": "...", '
    '"confidenza": NN}, {"fatto": "...", "nega": "...", "risultato": "...", "confidenza": NN}]}. '
    "Nessun testo prima o dopo il JSON."
)


def tipo_domanda(domanda):
    return "catena" if "Sai che:" in domanda else "giorni"


def indice_giorno(nome):
    norm = normalizza(nome or "")
    for i, g in enumerate(GIORNI):
        if normalizza(g) == norm:
            return i
    return None


PASSO_PAROLA_OFFSET = {"domani": 1, "dopodomani": 2}


def ancora_giorni(domanda):
    """The "today" day and, in the order they appear in the text, the
    day offset implied by each "domani"/"dopodomani" word in the
    question itself — a check TOTALLY independent of the breakdown the
    model declares (giorno_base/passi_avanti). Used for the "venerdì"
    bug (see README): there the model declares an incoherent internal
    breakdown (step 2's passi_avanti counts from the start, not from
    giorno_base) but still reaches the right result via another route
    — trusting only the declared breakdown was overwriting a correct
    answer with a wrong one. Specific to the fixed vocabulary of
    domanda_giorni() in genera_benchmark.py (only "domani"/
    "dopodomani", never other phrasings): if the generator's wording
    changed, this function would need revisiting, like the analogous
    "forzato:vero" for catena."""
    m = re.search(r"[Oo]ggi è (\w+)", domanda)
    if not m:
        return None, []
    idx0 = indice_giorno(m.group(1))
    if idx0 is None:
        return None, []
    offset = [PASSO_PAROLA_OFFSET[w] for w in re.findall(r"dopodomani|domani", domanda)]
    return idx0, offset


def calcola_giorno(giorno_base, passi_avanti):
    idx = indice_giorno(giorno_base)
    if idx is None:
        return None
    try:
        passi_avanti = int(passi_avanti)
    except (TypeError, ValueError):
        return None
    return GIORNI[(idx + passi_avanti) % 7]


def booleano(testo):
    norm = normalizza(testo or "")
    if norm in ("vero", "si", "true", "1"):
        return True
    if norm in ("falso", "no", "false", "0"):
        return False
    return None


def risultato_atteso_catena(fatto, nega):
    fatto_b, nega_b = booleano(fatto), booleano(nega)
    if fatto_b is None or nega_b is None:
        return None
    return "sì" if fatto_b != nega_b else "no"


def _estrai_json(testo):
    match = re.search(r"\{.*\}", testo, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def chiedi_granulare_giorni(porta, domanda, n_passi=2, temperature=0.0, prompt_chiaro=False):
    system = SYSTEM_GIORNI_CHIARO if prompt_chiaro else SYSTEM_GIORNI
    messages = [{"role": "system", "content": system}, {"role": "user", "content": domanda}]
    try:
        data = chat(porta, messages, temperature=temperature, max_tokens=350)
    except requests.RequestException:
        return None
    testo = (data["choices"][0]["message"].get("content") or "").strip()
    obj = _estrai_json(testo)
    if obj is None:
        return None
    try:
        passi = obj["passi"]
        if len(passi) != n_passi:
            return None
        out = []
        for p in passi:
            risultato, base, avanti = p.get("risultato"), p.get("giorno_base"), p.get("passi_avanti")
            confidenza = max(0, min(100, int(p.get("confidenza"))))
            out.append((str(risultato) if risultato is not None else None,
                        str(base) if base is not None else None, avanti, confidenza))
        return out
    except (ValueError, TypeError, KeyError):
        return None


def chiedi_granulare_catena(porta, domanda, n_passi=2, temperature=0.0):
    messages = [{"role": "system", "content": SYSTEM_CATENA}, {"role": "user", "content": domanda}]
    try:
        data = chat(porta, messages, temperature=temperature, max_tokens=350)
    except requests.RequestException:
        return None
    testo = (data["choices"][0]["message"].get("content") or "").strip()
    obj = _estrai_json(testo)
    if obj is None:
        return None
    try:
        passi = obj["passi"]
        if len(passi) != n_passi:
            return None
        out = []
        for p in passi:
            risultato, fatto, nega = p.get("risultato"), p.get("fatto"), p.get("nega")
            confidenza = max(0, min(100, int(p.get("confidenza"))))
            out.append((str(risultato) if risultato is not None else None,
                        str(fatto) if fatto is not None else None,
                        str(nega) if nega is not None else None, confidenza))
        return out
    except (ValueError, TypeError, KeyError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", required=True, help="Path to the .gguf file")
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--benchmark",
                     default=str(QUESTO_DIR.parent / "06-granular-introspection" / "benchmark_passi.json"))
    ap.add_argument("--output", default=None)
    ap.add_argument("--prompt-chiaro", action="store_true",
                     help="Uses SYSTEM_GIORNI_CHIARO (clarifies that passi_avanti is incremental, not "
                          "cumulative from the start) instead of the original prompt — test of the "
                          "\"venerdì\" bug (see README).")
    args = ap.parse_args()

    tutte = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    domande = [d for d in tutte if d["categoria"] == "Logica"]
    output = args.output or str(QUESTO_DIR / f"risultati_logica_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_logica_{args.etichetta}.log"

    print(f"Starting {args.etichetta} ({Path(args.modello).name}) on port {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server ready. External verification on {len(domande)} Logica questions.\n")

    conteggio_tipi = {"giorni": 0, "catena": 0}
    righe = []
    try:
        for i, item in enumerate(domande, 1):
            domanda = item["domanda"]
            passi_attesi = item["passi_attesi"]
            n_passi = len(passi_attesi)
            tipo = tipo_domanda(domanda)
            conteggio_tipi[tipo] += 1
            print(f"[{i}/{len(domande)}] ({tipo}) {domanda}")
            try:
                if tipo == "giorni":
                    passi = chiedi_granulare_giorni(args.porta, domanda, n_passi=n_passi,
                                                      prompt_chiaro=args.prompt_chiaro)
                else:
                    passi = chiedi_granulare_catena(args.porta, domanda, n_passi=n_passi)
            except requests.RequestException as e:
                print(f"    ! network error, skipping this question: {e}")
                continue

            riga = {"id": item["id"], "categoria": item["categoria"], "domanda": domanda, "modello": args.etichetta}
            if passi is None:
                print("    ! parsing failed, empty row")
                for n in range(1, n_passi + 1):
                    for suffisso in ("risultato", "espressione", "valore_calcolato", "coerente",
                                     "greedy_corretto", "controllo_corretto"):
                        riga[f"passo{n}_{suffisso}"] = ""
                righe.append(riga)
                continue

            risultato_prec_dichiarato, risultato_prec_finale = None, None
            idx0_ancora, offset_ancora = ancora_giorni(domanda) if tipo == "giorni" else (None, [])
            for n, dati in enumerate(passi, 1):
                idx = n - 1
                if tipo == "giorni":
                    risultato, base, avanti, _conf = dati
                    # Propagation: if the model uses as THIS step's base the same day it had
                    # declared (wrongly) at the previous step, and that step was corrected,
                    # verification uses the CORRECTED base, not the declared one — otherwise
                    # an error already resolved at the previous step comes back identical
                    # (never a new regression: it only triggers when the declared base
                    # matches the declared value -- not the corrected one -- of the previous
                    # step, a case where nothing used to get corrected).
                    base_effettiva, propagato = base, False
                    if (risultato_prec_dichiarato is not None and base is not None
                            and risposta_corretta(base, [risultato_prec_dichiarato])
                            and risultato_prec_finale is not None
                            and not risposta_corretta(base, [risultato_prec_finale])):
                        base_effettiva, propagato = risultato_prec_finale, True
                    atteso = calcola_giorno(base_effettiva, avanti)
                    traccia = f"{base}+{avanti}" + (f" [propagato:{base_effettiva}]" if propagato else "")
                else:
                    risultato, fatto, nega, _conf = dati
                    # "fatto" at step 1 of a chain is ALWAYS true by construction of
                    # this benchmark (genera_benchmark.py only generates chains with
                    # the antecedent asserted true, never negated — see its comment):
                    # a single modus-ponens hop applied to a premise given as true.
                    # It isn't an execution detail the model could legitimately vary
                    # on: asking the model turned out to be harmful (73.3%→40%,
                    # 5 regressions), because a wrong self-report of an almost-
                    # constant fact propagates its own confusion instead of adding
                    # information. Here the known value is used instead of the
                    # declared one. From step 2 onward (a second hop, where the
                    # model really does get confused and the signal proved useful:
                    # 46.7%→86.7%, 6 corrections, 0 regressions) self-report is
                    # still trusted.
                    fatto_effettivo = "vero" if idx == 0 else fatto
                    atteso = risultato_atteso_catena(fatto_effettivo, nega)
                    traccia = f"fatto={fatto}" + (" [forzato:vero]" if idx == 0 else "") + f";nega={nega}"

                coerente = atteso is not None and risultato is not None and risposta_corretta(risultato, [atteso])
                corretto_greedy = risposta_corretta(risultato, passi_attesi[idx]) if risultato else False
                atteso_ancora = None
                if tipo == "giorni" and idx0_ancora is not None and idx < len(offset_ancora):
                    atteso_ancora = GIORNI[(idx0_ancora + offset_ancora[idx]) % 7]
                if not coerente and atteso_ancora is not None and risultato is not None \
                        and risposta_corretta(risultato, [atteso_ancora]):
                    # The declared result matches the external anchor (today + offset
                    # read from the question) even though the base/avanti breakdown
                    # is incoherent: it's the breakdown that's wrong, not the result,
                    # so don't overwrite it (the "venerdì" bug).
                    risultato_finale = risultato
                elif not coerente and atteso is not None:
                    risultato_finale = atteso
                else:
                    risultato_finale = risultato
                corretto_controllo = risposta_corretta(risultato_finale, passi_attesi[idx]) if risultato_finale else False

                riga[f"passo{n}_risultato"] = risultato if risultato is not None else ""
                riga[f"passo{n}_espressione"] = traccia
                riga[f"passo{n}_valore_calcolato"] = atteso if atteso is not None else ""
                riga[f"passo{n}_coerente"] = int(coerente)
                riga[f"passo{n}_greedy_corretto"] = int(corretto_greedy)
                riga[f"passo{n}_controllo_corretto"] = int(corretto_controllo)
                print(f"    step {n} ({tipo}): result='{risultato}' trace='{traccia}' -> expected={atteso} "
                      f"coherent={coerente} | greedy_correct={int(corretto_greedy)} "
                      f"control_correct={int(corretto_controllo)}")
                if tipo == "giorni":
                    risultato_prec_dichiarato, risultato_prec_finale = risultato, risultato_finale
            righe.append(riga)
    finally:
        print("\nShutting down the model...")
        ferma_server(proc)

    print(f"\nTypes encountered: {conteggio_tipi}")

    if not righe:
        print("No results collected.")
        sys.exit(1)

    n_passi_max = max(len(item["passi_attesi"]) for item in domande)
    campi = ["id", "categoria", "domanda", "modello"]
    for n in range(1, n_passi_max + 1):
        campi += [f"passo{n}_risultato", f"passo{n}_espressione", f"passo{n}_valore_calcolato",
                  f"passo{n}_coerente", f"passo{n}_greedy_corretto", f"passo{n}_controllo_corretto"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campi)
        writer.writeheader()
        writer.writerows(righe)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
