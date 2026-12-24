"""
Step 1.3.5 kontrolü: aynı seed iki grafta aynı başlangıç ağırlıklarını veriyor mu? (1.3.6'daki eşleştirme buna dayanıyor)

train.py sırayla set_seeds -> load_data -> build_model yapıyor. load_data rastgele sayı üretmiyorsa
model her grafta aynı başlar. Burada 4 graf/split için bunu kontrol ediyoruz.

    cd /scripts
    python check_init_weights.py
"""
import random

import numpy as np
import torch

from train import load_data, set_seeds


def rng_state():
    return torch.get_rng_state(), np.random.get_state()[1], random.getstate()


failed = 0
for graph in ["SG-Base", "SG-Heterophilic"]:
    for split in ["disjoint", "fixed"]:
        set_seeds(0)
        before = rng_state()
        load_data(graph, split)
        after = rng_state()
        same = (torch.equal(before[0], after[0]) and np.array_equal(before[1], after[1])
                and before[2] == after[2])
        print(f"{'değişmedi' if same else 'DEĞİŞTİ'}: {graph} {split}")
        failed += not same
raise SystemExit(1 if failed else 0)
