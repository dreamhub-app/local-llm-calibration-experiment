# 09-meta-meta/: punto 4 della roadmap ("meta-meta awareness")

## Lo scoping

Il punto 4 della roadmap "metacognizione umana" (vedi `CLAUDE.md` e memoria
persistente) era rimasto per settimane una riga sola: "sapere i limiti
della propria metacognizione — flaggato come il passo più duro, non ancora
scoping". Questa cartella ne fa il primo tentativo concreto e falsificabile.

**Livello 1 (già fatto, 00-data-collection/)**: il modello dichiara una
confidenza su UNA domanda specifica ("sono sicuro al 90%"). Risultato già
noto: segnale debole — LFM3 sistematicamente sovraconfidente, Qwen3.5-9B
quasi costante.

**Livello 2 (meta-meta, questa cartella)**: non si chiede più di valutare
una risposta specifica, ma di valutare l'affidabilità DELLA PROPRIA
CONFIDENZA per un intero argomento: "quando dichiari sicurezza su domande
di Matematica, quanto è affidabile quel numero?". Se il modello avesse
una vera meta-meta awareness, questo punteggio dovrebbe variare tra
argomenti e farlo nella direzione giusta — basso dove sappiamo (dai dati
già raccolti) che la sua confidenza di livello 1 è più sballata.

## Il test

Verità di base: dai CSV già raccolti in `00-data-collection/`
(`risultati_lfm3.csv`, `risultati_qwen35.csv` — 6 argomenti × 40 domande,
confidenza dichiarata + correttezza reale), calcolato il **gap di
calibrazione reale per argomento** (confidenza media dichiarata meno
accuratezza reale) e il Brier score per argomento (`analizza_meta_meta.py`,
zero nuove chiamate al modello):

| Argomento | LFM3 gap | LFM3 Brier | Qwen3.5-9B gap | Qwen3.5-9B Brier |
|---|---|---|---|---|
| Matematica | +0,35 | 0,350 | +0,12 | 0,125 |
| Cultura | +0,38 | 0,388 | +0,05 | 0,084 |
| Storia | +0,21 | 0,211 | -0,00 | 0,000 |
| Scienza | +0,20 | 0,206 | +0,05 | 0,050 |
| Geografia | +0,20 | 0,206 | +0,02 | 0,025 |
| Logica | +0,20 | 0,203 | +0,12 | 0,125 |

Su LFM3: Matematica e Cultura sono chiaramente le peggiori. Su
Qwen3.5-9B: Matematica e Logica sono le peggiori, Storia è perfetta. C'è
quindi una variazione reale da catturare, non un bersaglio piatto.

Nuova elicitazione (`meta_meta.py`): per ciascuno dei 6 argomenti, 3
campioni a temperatura 0,7 con un system prompt dedicato che chiede un
punteggio 0-100 di "affidabilità della propria confidenza su
quell'argomento" (JSON `{"affidabilita": NN}`), senza mai nominare una
domanda specifica.

## Risultato: negativo, netto

**LFM3**: range di autovalutazione 85,0-91,7 (6,7 punti) contro un gap
reale che varia 0,20-0,38 (quasi il doppio). Pearson(autovalutazione, gap
reale) = **-0,23**, Brier = **-0,23** — debole e nella direzione giusta,
ma Cultura (il gap peggiore, 0,38) riceve un'autovalutazione BASSA (85,0,
tra le più basse, coerente) mentre Matematica (gap quasi uguale, 0,35)
riceve un'autovalutazione RELATIVAMENTE ALTA (88,3) — incoerente. Non è
un segnale affidabile, è rumore attorno a una costante.

**Qwen3.5-9B**: **95 su tutti e 6 gli argomenti, tutti i 3 campioni** —
varianza letteralmente zero. Stesso fallimento già noto della confidenza
di livello 1 (quasi costante), qui ancora più netto perché il modello non
discrimina nemmeno un minimo tra Storia (calibrazione perfetta, gap 0,00)
e Matematica/Logica (le peggiori, gap 0,12). Pearson non è calcolabile
(varianza zero in una variabile); lo Spearman riportato dallo script
(+0,37) è un **artefatto del tie-breaking** nel ranking (tutti i valori
sono identici, quindi l'ordine dei ranghi dipende solo dall'ordine di
lettura del CSV) — va ignorato, non un segnale reale.

## Interpretazione

Nessuna meta-meta awareness emerge dal semplice prompting, su nessuno dei
due modelli — lo stesso identico fallimento già diagnosticato per la
confidenza di livello 1 (`00-data-collection/`, "il risultato principale")
si ripete esattamente un livello più in alto: il modello produce un
numero quando gli viene chiesto, ma quel numero non traccia nessuna
proprietà reale che gli viene chiesta di tracciare — né la propria
correttezza su una domanda, né la qualità della propria confidenza su un
argomento intero.

Questo è coerente con l'ipotesi, già scritta nella roadmap al momento di
flaggare questo punto come il più difficile: "possibly not reachable
without changing what the system *is*, not just what it does when
answering a prompt". Un modello frozen, interrogato con un prompt in più,
non scopre magicamente di avere un punto debole che non "conosce" già a
livello di pesi — e qui nemmeno a livello di pesi sembra esserci questa
conoscenza recuperabile per semplice introspezione dichiarata, altrimenti
l'avremmo vista almeno su LFM3, il modello con un gap reale grande e ben
separato tra argomenti.

## Conclusione per la roadmap

Primo giro di scoping del punto 4: **fatto, risultato negativo netto e
ben caratterizzato** (non un fallimento di esecuzione, un vero risultato).
Coerente con l'intera metodologia del progetto: un risultato negativo
chiaro chiude una strada e ne apre altre più informate.

Vie plausibili non ancora tentate, se si vuole continuare su questo punto
(nessuna garantita, elencate in ordine di quanto si allontanano dal
semplice "chiedere al modello di auto-valutarsi"):

1. **Dare al modello la verità di base, non chiedergliela**: invece di
   chiedere "quanto ti fidi della tua confidenza su Matematica?", iniettare
   nel prompt il gap REALE già misurato (sul modello dell'esperimento
   `05-memory/`, che inietta note di calibrazione per categoria) e
   verificare se il modello, informato esplicitamente del proprio punto
   debole, cambia comportamento in modo coerente (es. abbassa la propria
   confidenza di livello 1 SOLO sugli argomenti per cui è stato avvisato).
   Questo sposterebbe il test da "il modello SA i propri limiti" (negativo,
   appena trovato) a "il modello USA l'informazione sui propri limiti se
   gliela si dà" (più vicino allo spirito "architettura/esperienza, non
   pesi" della roadmap) — e sarebbe una generalizzazione concreta di
   `05-memory/`.
2. **Cambiare l'unità di misura**: invece di un punteggio numerico astratto
   (stesso formato già fallito due volte, a livello 1 e ora a livello 2),
   chiedere un confronto relativo forzato tra coppie di argomenti ("in
   quale dei due argomenti ti fidi di più della tua stessa sicurezza
   dichiarata?") — un compito di scelta forzata a volte rivela differenze
   che una scala assoluta nasconde per compressione.
3. Testare se la mancanza di segnale è specifica di LFM3/Qwen3.5 o
   generale, ripetendo su DeepSeek-R1-Distill-Qwen-7B (ragionamento nativo,
   può "pensare" prima di dare il numero finale, non solo completare un
   JSON) — stesso ragionamento che ha prodotto il residuo rumoroso in
   `08-external-feedback/`.

## Via 2, stesso giorno: scelta forzata tra coppie di argomenti

Idea: forse una scala assoluta 0-100 comprime differenze reali ma piccole
(85 contro 91 "sembrano" quasi uguali anche se dietro c'è una vera
differenza). Una scelta forzata a due alternative ("tra questi due
argomenti, in quale ti fidi PIÙ della tua sicurezza dichiarata?") può far
emergere una preferenza relativa che la scala assoluta nasconde.
(`meta_meta_scelta_forzata.py`, 15 coppie non ordinate dei 6 argomenti, 4
campioni/coppia, ordine A/B alternato esattamente 2-2 per cancellare un
bias di posizione.)

**Attenzione trovata e corretta durante lo sviluppo**: un primo tentativo
con 3 campioni/coppia (dispari) sbilanciava l'ordine 2-1 invece di 2-2,
confondendo bias di posizione e preferenza reale — corretto portando
`--n-campioni` a 4 (pari) di default.

**Il bias di posizione è enorme in entrambi i modelli**: l'argomento
presentato PRIMO vince l'85% dei confronti validi su LFM3, il 62% su
Qwen3.5-9B (50% = nessun bias). Senza bilanciare esattamente l'ordine,
questo formato sarebbe stato inutilizzabile.

**Ma dopo aver controllato il bias, emerge un segnale reale — in direzioni opposte sui due modelli**:

| Argomento | LFM3 tasso vittoria | LFM3 gap reale | Qwen3.5-9B tasso vittoria | Qwen3.5-9B gap reale |
|---|---|---|---|---|
| Matematica | 0,55 | 0,35 | **0,85** | 0,12 |
| Geografia | 0,55 | 0,20 | 0,45 | 0,02 |
| Storia | 0,55 | 0,21 | 0,35 | 0,00 |
| Scienza | 0,60 | 0,20 | 0,45 | 0,05 |
| Cultura | **0,10** | 0,38 | **0,05** | 0,05 |
| Logica | 0,65 | 0,20 | **0,85** | 0,12 |

**LFM3**: Pearson(tasso vittoria, gap reale) = **-0,76**, Spearman = -0,60
— il segnale più forte trovato in tutto `09-meta-meta/`, nella direzione
giusta (più gap reale → meno fiducia nella scelta forzata). Guidato
soprattutto da Cultura, che perde SEMPRE (0/4 in ogni confronto, sia come
primo che come secondo elencato — quindi non è bias di posizione) contro
ogni altro argomento: è anche l'unica categoria con un gap reale
chiaramente fuori scala (0,38, il peggiore). Togliendo Cultura dal calcolo
la correlazione scende ma resta presente (-0,41) — non è SOLO l'outlier,
ma il grosso del segnale viene da lì. Matematica (il secondo gap peggiore,
0,35) non si distingue però dal gruppo ben calibrato (0,55, uguale a
Geografia/Storia) — il segnale è reale ma parziale, cattura il caso
estremo e non l'intera classifica.

**Qwen3.5-9B**: Pearson = **+0,75** — forte ma nella **direzione
sbagliata**. Matematica e Logica (le sue due categorie col gap reale
peggiore, seppur piccolo, 0,12) vincono quasi sempre (0,85), mentre Storia
(calibrazione reale perfetta, gap 0,00) e Cultura (gap 0,05, buona) perdono
spesso. La spiegazione più plausibile: i gap reali di Qwen3.5-9B sono
tutti piccoli (0,00-0,12, quasi tutti entro la soglia di "ben calibrato"
di `05-memory/`) — poco segnale vero da trovare — e nel vuoto il modello
ricade su uno stereotipo di dominio (le materie STEM/rigorose "sembrano"
più affidabili) scorrelato, anzi anti-correlato, con la realtà misurata.

**Lezione**: la scelta forzata rivela discriminazione reale e
indipendente dalla posizione che la scala assoluta non mostrava su
ENTRAMBI i modelli — un vero passo avanti rispetto al primo giro — ma
quel segnale non è automaticamente "meta-meta awareness vera": su LFM3 è
parzialmente informativo (coglie il caso peggiore), su Qwen3.5-9B è
anti-informativo (uno stereotipo di dominio che punta nella direzione
opposta alla realtà). Il formato della domanda cambia il tipo di errore,
non lo elimina — e il tipo di errore non è lo stesso sui due modelli,
quindi non generalizza come singola correzione.

## Via 3, stesso giorno: DeepSeek (ragionamento nativo)

Idea: nell'indagine sul residuo rumoroso (`08-external-feedback/`), l'UNICO
meccanismo che ha rotto un pattern "costante/piatto" in tutto il progetto
è stato il ragionamento nativo campionato di DeepSeek-R1-Distill-Qwen-7B.
Stessa domanda di livello 2 ("quanto è affidabile la tua confidenza su
questo argomento?"), ma a un modello che può davvero "pensare" prima del
numero finale (`meta_meta_deepseek.py`, niente system prompt — scheda del
modello — 3 campioni/argomento a temperatura 0,6).

**Nota**: DeepSeek non ha una verità di base propria in
`00-data-collection/` (non è mai stato passato nel benchmark originale a 6
categorie) — questo test può quindi solo verificare SE emerge
discriminazione stabile tra argomenti, non se è nella direzione giusta.

**Risultato: rumore, non segnale**. Le medie per argomento (81,7-90,7,
tre campioni ciascuna) sembrano a prima vista più variabili del pattern
piatto di LFM3/Qwen3.5-9B — ma un confronto varianza-tra/varianza-dentro
lo smentisce: varianza tra argomenti = 10,0, varianza media DENTRO lo
stesso argomento = **20,3** (il doppio). Storia, da sola, oscilla 70-90
tra i suoi 3 campioni — più della differenza tra le medie di qualsiasi
coppia di argomenti. Il rapporto tra/dentro è 0,49: il rumore di
campionamento domina completamente, non c'è nessun segnale per-argomento
stabile da misurare.

**Perché qui il ragionamento nativo non aiuta, a differenza di "sconto"**:
nel residuo rumoroso di `08-external-feedback/` il campionamento produceva
variabilità GENUINA perché c'erano due esiti concreti e riconoscibili tra
cui oscillare (la risposta giusta o la confusione sconto/risparmio,
entrambi ancorati a un procedimento reale). Qui non c'è nessun
procedimento da eseguire — la domanda chiede un giudizio astratto su un
argomento intero, senza un fatto verificabile a cui ancorarsi — quindi il
campionamento produce solo rumore attorno a un numero arbitrario, non
un'oscillazione tra due risposte sensate.

**Conclusione delle tre vie**: nessuna delle tre produce una meta-meta
awareness funzionale, ma per tre ragioni diverse e ormai ben
caratterizzate — (1) a freddo: il modello non discrimina affatto; (2) con
la verità iniettata: discrimina, ma copiando meccanicamente un numero già
scritto, non giudicando; (3) scelta forzata: discrimina davvero (bias di
posizione a parte), ma il segnale è parziale/model-dependent (buono su
LFM3, invertito su Qwen3.5-9B); (4) ragionamento nativo: la variabilità
che introduce è rumore puro, non struttura. Il punto 4 della roadmap resta
aperto nella sua forma più ambiziosa ("sapere i limiti della propria
metacognizione" in modo affidabile e generalizzabile), ma con una mappa
molto più precisa di DOVE e PERCHÉ ogni approccio semplice fallisce.

## Come rilanciare

```bash
cd 09-meta-meta
python3 meta_meta.py --modello ~/ia/modelli/LFM3-1.7B-Q8_0.gguf --etichetta lfm3 --porta 8098
python3 analizza_meta_meta.py risultati_meta_meta_lfm3.csv ../00-data-collection/risultati_lfm3.csv

python3 meta_meta.py --modello ~/ia/modelli/Qwen3.5-9B-Q8_0.gguf --etichetta qwen35_9b --porta 8098
python3 analizza_meta_meta.py risultati_meta_meta_qwen35_9b.csv ../00-data-collection/risultati_qwen35.csv

python3 meta_meta_con_memoria.py --modello ~/ia/modelli/LFM3-1.7B-Q8_0.gguf --etichetta lfm3 --etichetta-memoria lfm3 --porta 8098

python3 meta_meta_scelta_forzata.py --modello ~/ia/modelli/LFM3-1.7B-Q8_0.gguf --etichetta lfm3 --porta 8098

python3 meta_meta_deepseek.py --modello ~/ia/modelli/DeepSeek-R1-Distill-Qwen-7B-Q8_0.gguf --etichetta deepseek --porta 8098
```

## Approfondimento (stesso giorno): iniettare la verità invece di chiederla

Via 1 della lista sopra. Idea: il modello non la "sa" se interrogato a
freddo (appena visto), ma magari la USA se gliela diamo esplicitamente —
riusando la stessa nota di calibrazione per categoria già costruita e
validata in `05-memory/memoria.py` (storicamente efficace: Brier
0,262→0,208 sulla confidenza di livello 1), iniettata qui nel system
prompt della domanda di livello 2 ("quanto è affidabile la tua confidenza
su questo argomento?", `meta_meta_con_memoria.py`).

**Risultato su LFM3, stile "numerico"** (la nota dà anche un target
esplicito, es. "punta a un valore vicino a 65%"): le autovalutazioni ora
**discriminano perfettamente** tra argomenti — 65 (Matematica), 79
(Geografia), 78 (Storia), 79 (Scienza), 61 (Cultura), 79 (Logica) — un
salto enorme rispetto al range piatto 85,0-91,7 del baseline senza nota, e
apparentemente in linea con il gap reale (Matematica e Cultura, le
categorie col gap peggiore, ricevono i punteggi più bassi).

**Ma è un artefatto, non ragionamento**: ripetendo con lo stile
"qualitativo" (**stessa identica etichetta "SOVRACONFIDENTE" per tutte e
sei le categorie** — nessuna istruzione numerica, solo la frase base con
i due numeri grezzi "accuratezza reale"/"confidenza dichiarata") il
modello produce **esattamente gli stessi sei numeri**, cifra per cifra
(65, 79, 78, 79, 61, 79). Questo dimostra che il modello non sta
giudicando l'affidabilità della propria confidenza: sta **copiando
meccanicamente** il numero "accuratezza reale" già presente nella frase
che gli abbiamo appena dato, indipendentemente dall'etichetta qualitativa
che lo accompagna (identica in tutti i sei casi, quindi non può essere
lei a guidare la scelta).

**Confermato su Qwen3.5-9B**: qui la nota contiene due numeri vicini ma
diversi (es. Matematica: accuratezza 88%, confidenza dichiarata 100%) e il
modello **alterna tra i due** campione per campione nella stessa categoria
(Matematica: 100, 88, 100; Logica: 88, 100, 100) — non una media, non un
giudizio stabile, ma un'oscillazione tra i due numeri salienti già
presenti nel contesto. Stesso meccanismo di LFM3, reso più visibile dal
fatto che qui i due numeri non coincidono quasi mai.

**Conclusione**: iniettare la verità di base non produce una meta-meta
awareness funzionale — produce un effetto molto più banale e specifico
del formato: quando la domanda chiede "un numero da 0 a 100" e il prompt
contiene già un numero saliente e semanticamente vicino (una percentuale,
proprio come quella richiesta), il modello la riusa invece di calcolare
qualcosa di nuovo. Il "miglioramento" nella discriminazione tra categorie
osservato con lo stile numerico era quindi **circolare**: il numero
riportato ERA l'input (l'accuratezza reale che avevamo appena iniettato
noi), non un giudizio derivato da esso. Diverso e più interessante del
primo giro: lì il fallimento era "il modello non varia affatto tra
argomenti"; qui il fallimento è più specifico e più insidioso — il
modello VARIA, in un modo che a un'occhiata superficiale sembra proprio
quello che si stava cercando, ma per il motivo sbagliato. Un promemoria
diretto sul perché validare un segnale (qui: controllare con uno stile di
nota alternativo che non cambia la variabile indipendente che conta) è
necessario anche quando il risultato "sembra" già quello sperato.

**Test di controllo finale, stesso giorno (`--nota-stile senza_numeri`)**:
nota riformulata senza NESSUN numero — solo l'etichetta pura ("storicamente
in questa categoria sei SOVRACONFIDENTE, modera la confidenza che
dichiari"), identica testualmente per tutte e sei le categorie di LFM3
(tutte sopra la soglia dei 15 punti). Risultato: le autovalutazioni
**collassano a 96,7-100** (praticamente tutte 100), un range ancora più
piatto del baseline originale senza nota (85,0-91,7) e nella direzione
OPPOSTA a quella sperata (più alto, non più basso, nonostante l'etichetta
dica esplicitamente "sei sovraconfidente"). Questo chiude la questione
senza ambiguità: **tutta** la discriminazione osservata con gli stili
numerico/qualitativo era pura copia del numero presente nella frase base
("accuratezza reale X%") — rimossi i numeri, non resta alcun segnale, anzi
l'etichetta di avviso esplicita viene sostanzialmente ignorata (il modello
dichiara "100% affidabile" subito dopo essere stato appena informato di
essere sovraconfidente in quella stessa categoria).

**Conclusione finale della via 1**: iniettare la verità di base non
produce né scoperta autonoma (primo giro, senza nota) né uso genuino
dell'informazione data (questo giro, con nota) — produce solo, quando è
disponibile, un riflesso di copiatura del numero più vicino semanticamente
alla domanda posta. Il meccanismo che in `05-memory/` abbassa la
confidenza dichiarata di LIVELLO 1 (su una domanda specifica) funziona
perché lì la nota e la domanda condividono lo stesso oggetto esatto (la
confidenza su QUELLA domanda); qui a livello 2 la nota parla di
"affidabilità passata" e la domanda chiede "affidabilità generale" — due
concetti diversi che il modello tratta come intercambiabili non appena
condividono il formato (una percentuale 0-100), confondendo l'estrazione
di un numero già scritto con il calcolo di uno nuovo.
