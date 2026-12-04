# Punto 2 — un ciclo di controllo che agisce sul segnale

Costruisce su `../06-introspezione-granulare/`: lì la self-consistency per
passo si era dimostrata un buon segnale di *localizzazione* (su
Qwen3.5-4B, 7/8 = 88% dei casi con un solo passo sbagliato su due). Qui si
chiude il cerchio: non solo misurare il segnale, ma farci qualcosa — se un
passo è "a rischio", agire su quel passo invece che su tutta la catena.

## Idea e prima versione (naive): sostituisci col voto

`esegui_controllo.py` risolve ogni domanda a 2 passi del benchmark già
usato (`../06-introspezione-granulare/benchmark_passi.json`) in tre modi
sullo stesso dato:
- **greedy**: un solo campionamento a temperatura 0 (baseline di sempre).
- **voto_sempre**: voto di maggioranza su 5 campionamenti a temperatura
  0,8, su OGNI passo (limite superiore di accuratezza, costo massimo:
  richiede sempre il campionamento completo).
- **controllo (v1, naive)**: voto di maggioranza SOLO sui passi che la
  frazione d'accordo segnala "a rischio" (sotto `--soglia`, default 0,6),
  greedy altrove — l'idea originale del punto 2.

### Risultato v1 (01/12/2026, Qwen3.5-4B, 60 domande): negativo, ma informativo

| Variante | Accuratezza passo finale |
|---|---|
| Greedy (baseline) | 71,7% |
| Controllo v1 (naive) | 66,7% |

Il controllo naive **peggiora** l'accuratezza. Guardando i casi uno per
uno: **tutti e 16 i passi segnalati "a rischio" avevano un accordo ≤ 0,5**
— cioè al massimo 2 campionamenti su 5 d'accordo, mai una vera maggioranza.
A quel livello di disaccordo il "vincitore" del voto è spesso solo una
pluralità rumorosa tra risposte diverse, non più affidabile del greedy: su
7 passi dove il greedy era già giusto, il voto ne ha rotti 4 (57%); sui 9
dove il greedy era sbagliato, il voto ne ha corretti solo 2 (22%). Netto:
4 regressioni contro 2 correzioni.

**Lezione**: la self-consistency localizza bene *che* un passo è a rischio
(punto 1), ma a quel livello di disaccordo il voto stesso è troppo rumoroso
per essere anche la correzione — "segnalare rischio" e "sapere qual è la
risposta giusta" sono due problemi diversi, e il secondo richiede più
campioni di quanti ne bastano per il primo.

## Seconda versione: escalation + maggioranza vera prima di agire

Stessa infrastruttura, logica di decisione cambiata: quando un passo è "a
rischio" dal primo giro (5 campioni), **prima di sovrascrivere il greedy**
si campiona la stessa domanda altre `--n-escalazione` volte (default 5,
quindi 10 campioni totali sul pool combinato) e si sovrascrive solo se nel
pool combinato emerge una **maggioranza vera** (frazione > `--soglia-voto`,
default 0,5) — altrimenti il passo resta segnalato "a rischio" ma il
greedy non viene toccato. L'escalation gira solo sulle domande con almeno
un passo già segnalato, quindi il costo aggiuntivo resta limitato alla
minoranza di casi flaggata al primo giro (qui 13,3% dei passi).

### Risultato v2 (01/12/2026, Qwen3.5-4B, 60 domande, run indipendente)

| Variante | Accuratezza passo finale |
|---|---|
| Greedy (baseline) | 71,7% |
| Voto_sempre (1 giro, 5 campioni) | 81,7% (molto rumoroso: nel run precedente era 71,7% con lo stesso identico protocollo — vedi nota sotto) |
| Controllo v1 (naive, ri-misurato su questo run) | 71,7% (3 correzioni, 3 regressioni: si pareggiano) |
| **Controllo v2 (escalation + maggioranza vera)** | **73,3%** (1 correzione, **0 regressioni**) |

Dei 16 passi a rischio, l'escalation ha trovato una maggioranza vera solo
in 3 casi (gli altri 13 restano "a rischio, non corretto" anche dopo 10
campioni — il modello è genuinamente diviso, non solo per sfortuna del
campionamento). Ma in quei 3 casi azionati, zero regressioni (contro 3-4
della versione naive) e un guadagno netto, seppur piccolo.

**Nota sul rumore**: `voto_sempre` è cambiato da 71,7% a 81,7% tra due run
identici (stesso modello, stesso benchmark, stessa temperatura) solo per
la casualità del campionamento a temperatura 0,8 con appena 5 campioni —
un promemoria che con n così piccolo il voto di maggioranza stesso è una
stima rumorosa, non solo il segnale di accordo. Il confronto va quindi
letto come "prima indicazione qualitativa", non come effect size preciso:
servirebbero più run (o un benchmark più grande) per un numero stabile.

## Conclusione per il punto 2

Un ciclo di controllo che agisce sul segnale di self-consistency per passo
funziona meglio se **non si fida di una pluralità debole**: il segnale
dice bene *dove* guardare, ma per decidere *cosa* fare lì serve più
campionamento (o un altro tipo di intervento) prima di sovrascrivere la
risposta greedy — altrimenti si rischia di introdurre tanti errori nuovi
quanti se ne correggono. Con l'escalation selettiva il costo resta basso
(solo sul 13% dei passi) e il risultato netto è positivo, anche se modesto
e misurato su un solo paio di run.

## Limiti / prossimi passi

- Un solo paio di run su un benchmark di 60 domande: l'effect size di v2
  (+1,6 punti) non è da considerare stabile, solo il segno (nessuna
  regressione) sembra più solido del v1.
- La maggior parte dei passi "a rischio" (13/16 qui) restano irrisolti
  anche con l'escalation — il modello è spesso genuinamente diviso tra due
  risposte, non solo vittima di un campionamento sfortunato. Aumentare
  ulteriormente `--n-escalazione` potrebbe aiutare, con rendimenti
  probabilmente calanti; un'alternativa è un intervento diverso dal
  resampling puro (es. un re-ask mirato solo su quel passo con un prompt
  più diretto) per i passi che restano senza maggioranza.
- Non ancora provato su LFM3 o Qwen3.5-9B: dal punto 1 sappiamo che la
  localizzazione stessa è poco informativa su LFM3 (58%) e su Qwen3.5-9B
  non c'è quasi materiale su cui agire (troppo pochi errori) — replicare
  qui sarebbe a basso valore informativo aggiunto, coerente con la
  "zona intermedia di capacità" già documentata in `06-introspezione-granulare/README.md`.
