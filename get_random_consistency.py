#!/usr/bin/env python
"""
get_random_consistency.py

Compute random consistency for two aligned prediction lists (e.g., SMILES vs IUPAC outputs).

Usage examples
--------------
# Binary or sequence targets stored as a txt file
python get_random_consistency.py test.txt --type sequence

# Numeric targets (MSE consistency)
python get_random_consistency.py test.txt --type numeric
"""

import argparse
from collections import Counter
from pathlib import Path
import numpy as np


def extract_answer(text):
    split_pattern = '####'
    if split_pattern not in text:
        return text.strip().replace(',', '')
    else:
        _, ans = text.strip().split('####', 1)
        return ans.strip().replace(',', '')


def consistency_sequence(txt_file):
    ans_list = []
    with open(txt_file, encoding="utf-8") as f:
        lines = [line.split('||') for line in f.readlines() if (len(line) > 0 and not line.isspace()
                                                                             and len(line.split('||')) ==2 )]
    _, tgt_lines = list(zip(*lines))
    tgt_lines = list(tgt_lines)
    for tgt in tgt_lines:
        ans = extract_answer(tgt)
        if ans is None:
            continue
        ans_list.append(ans)
    n = len(ans_list)
    freqs = Counter(ans_list)
    rand_consist = sum((cnt / n) ** 2 for cnt in freqs.values())
    return rand_consist


def consistency_numeric(txt_file):
    ans_list = []
    with open(txt_file, encoding="utf-8") as f:
        lines = [line.split('||') for line in f.readlines() if (len(line) > 0 and not line.isspace()
                                                                             and len(line.split('||')) ==2 )]
    _, tgt_lines = list(zip(*lines))
    tgt_lines = list(tgt_lines)
    for tgt in tgt_lines:
        ans = extract_answer(tgt)
        if ans is None:
            continue
        ans_list.append(float(ans))
    ans_list = np.array(ans_list)
    #ans_list = np.concatenate([ans_list, ans_list])
    rand_consist = 2 * np.var(ans_list, ddof=1)
    return rand_consist
    

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--type", choices=["sequence", "numeric"],
                        required=True, help="Target type & consistency metric.")
    args = parser.parse_args()

    if args.type == "numeric":
        rand_consist = consistency_numeric(args.file)
        print(f"Random MSE baseline : {rand_consist:.6f}")
    else:
        rand_consist = consistency_sequence(args.file)
        print(f"Random match baseline: {rand_consist:.6%}")

if __name__ == "__main__":
    main()
