# Opzione 2 — cambiare l'approccio (conformal risk control)

Invece di stimare "quanto il modello si fida di sé" (opzione 1), qui si cerca una **soglia sul segnale di confidenza con una garanzia statistica formale**: *"tra le risposte accettate (confidenza ≥ soglia), l'errore reale è al massimo alpha, con probabilità ≥ 1-delta"* — calibrata su metà dei dati e verificata sull'altra metà, nessun addestramento del modello.

`conformal.py` implementa il metodo con un limite superiore esatto (Clopper-Pearson) sul tasso di errore, corretto con Bonferroni sul numero di soglie candidate testate (altrimenti la garanzia varrebbe solo per una soglia scelta in anticipo, non per la migliore trovata cercando). Ripete su 300 split casuali calibrazione/verifica, perché con 60 domande per modello un solo split sarebbe fuorviante.

## Risultato con 60 domande per modello (run iniziale)

| alpha (errore max tollerato) | LFM3 (errore reale ≈28%) | Qwen3.5 (errore reale ≈5%) |
|---|---|---|
| 0,05 / 0,10 | nessuna soglia valida | nessuna soglia valida |
| 0,20 | nessuna soglia valida | copertura 93,4%, errore reale 4,2% (45% degli split) |
| 0,30 | copertura 50%, errore reale 46,7% — trovata solo nello 0,3% degli split | copertura 96,9%, errore reale 2,9% (100% degli split) |

## Risultato dopo aver allargato il benchmark a 240 domande per modello

| alpha (errore max tollerato) | LFM3 (errore reale ≈26%) | Qwen3.5 (errore reale ≈7%) |
|---|---|---|
| 0,05 | nessuna soglia valida | nessuna soglia valida |
| 0,10 | nessuna soglia valida | **copertura 82,6%, errore reale 2,6%** (89% degli split) |
| 0,20 | nessuna soglia valida | **copertura 99,0%, errore reale 5,8%** (100% degli split) |
| 0,30 | copertura 57,2%, errore reale 24,4% — trovata nel 20,7% degli split (ancora inaffidabile) | copertura 99,0%, errore reale 5,9% (100% degli split) |

**Conferma esattamente l'ipotesi**: quadruplicando i dati, su Qwen3.5 è comparsa una garanzia affidabile ad `alpha=0,10` che prima non c'era (ora riesce nell'89% degli split, con errore reale 2,6% — ben sotto la soglia). Su LFM3 il miglioramento c'è (dallo 0,3% al 20,7% degli split che trovano una soglia ad alpha=0,30) ma resta troppo vicino al tasso di errore reale del modello (26%) per essere una garanzia su cui contare: va bene finché il target `alpha` resta comodamente sopra l'errore reale, qui non è ancora così.

**Conclusione pratica**: il metodo scala bene con più dati, esattamente come previsto. Per LFM3 servirebbe probabilmente un altro raddoppio o triplicazione del benchmark per rendere affidabile anche `alpha=0,20`.

## Da provare in seguito
- Rifare lo stesso confronto usando il segnale composito di `../01-post-hoc/` al posto della sola entropia (richiede comunque di tenere calibrazione e verifica separate da qualunque dato usato per allenare il composito).
- Allargare ulteriormente `benchmark.json` per vedere se `alpha=0,20` diventa affidabile anche per LFM3.
