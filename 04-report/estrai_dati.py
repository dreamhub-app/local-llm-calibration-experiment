import csv, json, math, importlib.util
from pathlib import Path

BASE = Path("/home/pascal2/progetti extra/calibrazione-llm")

def carica_modulo(path, nome):
    spec = importlib.util.spec_from_file_location(nome, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

rc = carica_modulo(BASE / "01-post-hoc" / "ricalibrazione_e_composito.py", "rc")
cf = carica_modulo(BASE / "02-conformal-risk-control" / "conformal.py", "cf")

out = {}
for etichetta in ("lfm3", "qwen35"):
    conf_dich, conf_entr, selfcons, y = rc.carica(etichetta)
    n = len(y)
    acc = float(y.mean())

    def bucket_table(arr):
        p100 = (arr * 100).astype(int)
        tab = []
        for inizio in range(0, 100, 20):
            fine = min(100, inizio + 20) - 1
            mask = (p100 >= inizio) & ((p100 <= fine) if fine < 99 else (p100 <= 100))
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            tab.append({"inizio": inizio, "fine": inizio + 19, "n": cnt, "acc": float(y[mask].mean())})
        return tab

    b_grezza = rc.brier(conf_dich, y)
    X_platt = conf_dich.reshape(-1, 1)
    oof_platt = rc.cv_out_of_fold(X_platt, y)
    b_platt = rc.brier(oof_platt, y)
    X_comp = __import__("numpy").column_stack([conf_dich, conf_entr, selfcons])
    oof_comp = rc.cv_out_of_fold(X_comp, y)
    b_comp = rc.brier(oof_comp, y)
    w_finale = rc.fit_logreg(X_comp, y)

    conformal_righe = []
    punteggio_entropia, y_cf = cf.carica(etichetta, "entropia")
    for alpha in (0.05, 0.10, 0.20, 0.30):
        r = cf.valuta_alpha(punteggio_entropia, y_cf, alpha, 0.10, 300, 0)
        conformal_righe.append({"alpha": alpha, **r})

    out[etichetta] = {
        "n": n, "accuratezza": acc,
        "brier_grezza": b_grezza, "brier_ricalibrata": b_platt, "brier_composito": b_comp,
        "pesi_composito": {"confidenza": float(w_finale[1]), "entropia": float(w_finale[2]), "self_consistency": float(w_finale[3])},
        "calib_confidenza_dichiarata": bucket_table(conf_dich),
        "calib_confidenza_entropia": bucket_table(conf_entr),
        "calib_self_consistency": bucket_table(selfcons),
        "calib_composito": bucket_table(oof_comp),
        "conformal": conformal_righe,
    }

print(json.dumps(out, indent=2, ensure_ascii=False))
