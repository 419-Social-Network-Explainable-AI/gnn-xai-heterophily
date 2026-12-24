"""
Step 1.3.5 kontrolü: her model ve split'ten rastgele bir koşuyu baştan eğitip runs/'taki kayıtla karşılaştırır.
Yeniden eğitilenler konteynerin içinde /tmp/recheck'e yazılır, dışarı çıkmaz.

    cd /scripts
    python check_repro.py
"""
import random
import sys

import numpy as np
import torch

import run_io
import train

RECHECK = "/tmp/recheck"
train.run_dir = lambda *a: run_io.run_dir(*a, root=RECHECK)
rng = random.Random()  # ayrı üreteç: train.main() içindeki set_seeds ortak random'u sıfırlıyor

failed = 0
for model in ["gin", "gcn"]:
    for split in ["disjoint", "fixed"]:
        graph, seed = rng.choice(["SG-Base", "SG-Heterophilic"]), rng.randrange(10)
        sys.argv = ["train.py", "--graph", graph, "--model", model, "--split", split, "--seed", str(seed)]
        train.main()
        m1, meta1, p1 = run_io.load_run(run_io.run_dir(graph, model, split, seed))
        m2, meta2, p2 = run_io.load_run(run_io.run_dir(graph, model, split, seed, root=RECHECK))
        same = (all(torch.equal(a, b) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))
                and np.array_equal(p1["probs"], p2["probs"])
                and meta1["selected_epoch"] == meta2["selected_epoch"]
                and meta1["accuracy"] == meta2["accuracy"])
        print(f"{'aynı' if same else 'FARKLI'}: {graph} {model} {split} seed{seed}")
        failed += not same
raise SystemExit(1 if failed else 0)
