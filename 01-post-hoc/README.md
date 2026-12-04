# Opzione 1 — correggere senza toccare il modello

Parte dai dati già raccolti in `../00-data-collection/` (non li modifica).

- `analizza.py` — il report base: Brier score e tabella di calibrazione per ciascuno dei tre segnali grezzi (confidenza dichiarata, entropia, self-consistency), per ciascun modello.
- `ricalibrazione_e_composito.py` — le due tecniche vere e proprie, valutate con cross-validation a 5 fold (così il Brier score riportato è onesto, non ottimistico, nonostante il campione piccolo):
  1. **Ricalibrazione (Platt scaling)**: raddrizza la sola confidenza dichiarata con una regressione logistica 1D.
  2. **Segnale composito**: combina le tre firme con una regressione logistica a 3 variabili.

## Risultato (run del 30/11/2026 su 60 domande, poi confermato su 240)

| Modello | Confidenza dichiarata, grezza | Ricalibrata | Composito (3 firme) |
|---|---|---|---|
| LFM3-1.7B (60 domande) | Brier 0,261 | Brier 0,204 (+22%) | **Brier 0,201 (+23%)** |
| Qwen3.5-9B (60 domande) | Brier 0,050 | Brier 0,050 (+0%) | **Brier 0,035 (+31%)** |
| LFM3-1.7B (240 domande) | Brier 0,262 | Brier 0,198 (+25%) | **Brier 0,179 (+32%)** |
| Qwen3.5-9B (240 domande) | Brier 0,068 | Brier 0,063 (+8%) | **Brier 0,041 (+41%)** |

**La ricalibrazione da sola ha un limite strutturale**: può solo correggere un *livello* sbagliato (sposta la scala), non può creare discriminazione dove il segnale originale non ne ha. Su Qwen3.5 la confidenza dichiarata è quasi una costante (100% su quasi tutte le domande): ricalibrarla sposta quel livello al valore medio giusto, ma resta comunque debole nel distinguere le domande rischiose da quelle sicure.

**Il segnale composito invece funziona bene**, su entrambi i modelli, perché si appoggia sull'entropia e sulla self-consistency (pesi di gran lunga maggiori di quello della confidenza dichiarata in ogni fit — anzi, nel run a 240 domande il peso della confidenza dichiarata diventa **negativo** in entrambi i modelli: il modello composito ha imparato che quel segnale, da solo, è più rumore che informazione). Con 240 domande il composito mostra una progressione pulita e monotona: su LFM3, l'accuratezza reale sale da 0% (bucket 20-39%) a 68,2% a 74,6% a 78,9% (bucket 80-99%); su Qwen3.5 da 25% a 25% a 64,3% a 97,7%. Il segnale composito sa davvero distinguere le domande rischiose da quelle sicure — la confidenza dichiarata da sola no.

## Idee non ancora implementate (a basso rapporto beneficio/sforzo con 60 domande per modello)
- Self-consistency "semantica": raggruppare risposte equivalenti nel significato invece che nella stringa esatta (richiederebbe un'altra chiamata al modello come giudice, o un embedding).
- Allargare il benchmark (più di 60 domande) per ridurre il rumore statistico, specialmente nei bucket con pochi esempi.
