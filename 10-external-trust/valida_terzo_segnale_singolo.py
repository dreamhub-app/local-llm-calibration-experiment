#!/usr/bin/env python3
"""Validates the third signal on raccolta_terzo_segnale_singolo.py's
output -- the retry after raccolta_terzo_segnale.py's first attempt
turned out degenerate (0% accuracy ground truth) for Qwen3.5-4B/9B on
`livello4`. Same leave-one-out methodology and frozen gamma=0.3 as
valida_terzo_segnale.py; just points at the "_singolo" files."""
import sys
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR))
from valida_terzo_segnale import carica, valuta  # noqa: E402


def main():
    for etichetta, nome in [("lfm3", "LFM3-1.7B"), ("qwen35_4b", "Qwen3.5-4B"), ("qwen35_9b", "Qwen3.5-9B")]:
        path = QUESTO_DIR / f"risultati_terzo_segnale_singolo_{etichetta}.csv"
        if not path.exists():
            print(f"(missing: {path.name}, skipped)")
            continue
        righe = carica(path)
        valuta(nome, righe)


if __name__ == "__main__":
    main()
