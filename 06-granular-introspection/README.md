# Punto 1 — introspezione granulare per singolo passo di ragionamento

Costruisce sul punto 0 (`../05-memory/`): non più una sola confidenza per
l'intera risposta, ma un segnale per ciascun passo di un ragionamento a più
fasi — per poter localizzare *quale* passo è debole, prerequisito del punto
2 della roadmap (un ciclo di controllo che agisca solo sul passo incerto).

## Struttura

- `genera_benchmark.py` → `benchmark_passi.json`: 60 problemi a **esattamente
  2 passi fissi** (30 Matematica: acquisti/velocità/sconti a due fasi; 30
  Logica: catene di 2 deduzioni modus-ponens o giorni della settimana). La
  verità di base per ENTRAMBI i passi è calcolata in Python nel generatore
  stesso (mai scritta a mano), quindi garantita corretta per costruzione.
  Nota: solo 5 template sottostanti generano le 60 domande (varietà
  superficiale via nomi/numeri random, non 60 problemi concettualmente
  distinti) — sufficiente per un primo giro, da ampliare se si satura.
- `run_introspezione.py`: per ogni domanda raccoglie, riusando l'infrastruttura
  di avvio/arresto di `../00-data-collection/run_calibrazione.py`:
  1. **globale**: una confidenza dichiarata sull'intero problema (il
     protocollo di sempre, per confronto).
  2. **granulare dichiarata**: un JSON con un risultato+confidenza per
     ciascuno dei 2 passi (temperatura 0).
  3. **granulare self-consistency**: lo stesso JSON a 2 passi richiesto 5
     volte a temperatura 0,8; per ciascun passo, la frazione di campioni
     d'accordo su quel singolo risultato.
- `analizza_passi.py`: Brier score e test di localizzazione (quando c'è
  esattamente un passo sbagliato su due, il segnale su quel passo è più
  "a rischio" di quello sul passo giusto?) per ciascuno dei tre segnali.

## Risultato (01/12/2026, Qwen3.5-4B, 60 domande)

Primo giro (solo confidenza dichiarata, globale+granulare): **negativo ma
informativo**. Qwen3.5-4B dichiara sempre 100% di confidenza, sia globale
che per ciascun passo — zero varianza in tutte le 60 domande. Il
miglioramento di Brier osservato passando da globale a granulare (0,333 →
0,150) non era calibrazione: con confidenza costante, Brier = 1 −
accuratezza per costruzione. L'effetto reale era che **forzare un formato a
2 passi espliciti aumenta l'accuratezza** (66,7% → 91,7%/78,3%), un effetto
"chain-of-thought via structured output" noto in letteratura, ma diverso da
quello cercato. Controllato anche sui CSV di `00-data-collection/`: pure LFM3
e Qwen3.5-9B dichiarano quasi sempre 100% — la confidenza dichiarata è un
segnale debole anche alla granularità del passo, coerente con `01-post-hoc/`.

Secondo giro (aggiunta la self-consistency per passo): **funziona**.

| Segnale | Brier score (media sui 2 passi) | Localizzazione (8 casi con un solo passo sbagliato) |
|---|---|---|
| Globale (confidenza unica) | 0,333 | n/a |
| Granulare, confidenza dichiarata | 0,150 | 0/8 (0%) |
| **Granulare, self-consistency** | **0,102** | **7/8 (88%)** |

La self-consistency per passo localizza correttamente il passo debole in 7
casi su 8. L'unico caso mancato (p40) è un errore "sicuro e sistematico": il
modello sbaglia nello stesso modo in tutti i 5 campionamenti (accordo 1,0
anche sul passo sbagliato) — il limite noto della self-consistency (non
distingue un errore deterministico da una risposta giusta), già descritto
in `01-post-hoc/`.

## Esteso a LFM3 e Qwen3.5-9B (01/12/2026): la qualità della localizzazione dipende dal modello

Stesso benchmark, stesso protocollo, sui tre modelli disponibili:

| Modello | Accuratezza globale → passo finale | Brier granulare (confidenza / self-consistency) | Localizzazione self-consistency |
|---|---|---|---|
| LFM3-1.7B | 21,7% → 37,9% | 0,499 / 0,248 | 14/24 = 58% (poco meglio del caso) |
| Qwen3.5-9B | 76,7% → 96,7% | 0,017 / 0,026 | 2/2 = 100% (n troppo piccolo per fidarsi) |
| Qwen3.5-4B | 66,7% → 78,3% | 0,150 / 0,102 | 7/8 = 88% (il più informativo) |

Due conferme e una scoperta:
- **L'effetto "il formato a 2 passi aumenta l'accuratezza reale" è robusto**
  su tutti e tre i modelli, non un caso isolato di Qwen3.5-4B.
- **La confidenza dichiarata per passo resta inutile ovunque** (quasi
  sempre 100%, confermato anche su LFM3 e Qwen3.5-9B — stesso limite già
  noto a livello di risposta intera).
- **La qualità della localizzazione via self-consistency dipende dalla
  capacità del modello sul compito specifico**, non solo dall'esistere del
  segnale: su LFM3 (molto debole qui, 38% di accuratezza sul passo finale)
  la self-consistency è poco più informativa del caso; su Qwen3.5-9B ci
  sono troppo pochi errori reali per dire qualcosa (n=2, non un risultato
  robusto anche se il 100% sembra ottimo); Qwen3.5-4B si è rivelato il
  punto debole giusto — abbastanza capace da avere un segnale di
  self-consistency sensato, abbastanza fallibile da avere un campione di
  errori su cui misurarlo. Per questo tipo di esperimento conta scegliere
  un modello nella "zona intermedia" di capacità sul compito, non il più
  forte o il più debole disponibile.

Nota sul Brier basso di Qwen3.5-9B: non è prova di buona calibrazione, è lo
stesso artefatto statistico già visto (quando l'accuratezza è vicinissima
al 100% e il segnale è quasi costante al massimo, il Brier è basso per
costruzione, non perché il segnale discrimini qualcosa). La metrica che
conta per questo esperimento è la localizzazione, non il Brier da solo.

## Limiti noti / prossimi passi

- Il benchmark è piccolo (60 domande, 5 template) e a 2 passi fissi — non
  testato su catene più lunghe o più eterogenee.
- Non ancora testato con DeepSeek-R1-Distill-Qwen-7B (il modello scaricato
  pensato per un ragionamento a catena "genuino" invece che forzato in
  JSON) — richiede un adattamento della pipeline (niente system prompt,
  temperatura 0,5-0,7, vedi memoria di progetto).
- Prossimo passo della roadmap: punto 2, un ciclo di controllo che usi
  questo segnale per *agire* (es. rifare solo il passo con accordo basso
  invece di tutta la catena) — ha senso solo ora che il segnale di
  localizzazione è dimostrato affidabile, e solo su modelli nella "zona
  intermedia" di capacità dove c'è un campione di errori reali da gestire.
